//! File ranges, tensor scales and indirect addresses for the Qwen4 experts.

use crate::base::die_msg;
use crate::engine::expert_store::{EXPERT_STORE_PARTS, FileSpan};
use crate::engine::safetensors::{Tensor, TensorIndex};

use super::TOTAL_BACKBONE_EXPERTS;
use super::params::{
    ExpertFormat, Q4_EXPERT_ELEMENTS, Q4_EXPERT_MATRICES, Q4_EXPERT_SCALE_BYTES, Q4_EXPERTS,
    Q4_FP8_BLK, Q4_HIDDEN, Q4_LAYERS, Q4_MOE_INTER, Q4_NVFP4_GROUP, Q4ExpertAddr,
};

/// The store reads up to three matrices and three arrays of NVFP4 block scales.
pub(super) const EXPERT_PARTS: usize = 2 * Q4_EXPERT_MATRICES;
const _: () = assert!(EXPERT_PARTS <= EXPERT_STORE_PARTS && EXPERT_PARTS <= u8::MAX as usize);
/// Gate and up project the hidden vector. Down projects the intermediate vector.
const PROJECTIONS: [(&str, usize, usize); Q4_EXPERT_MATRICES] = [
    ("gate_proj", Q4_MOE_INTER, Q4_HIDDEN),
    ("up_proj", Q4_MOE_INTER, Q4_HIDDEN),
    ("down_proj", Q4_HIDDEN, Q4_MOE_INTER),
];

/// One matrix or scale array within a coalesced expert read.
#[derive(Clone, Copy, Default)]
struct Part {
    /// Index of the read within the expert's slot.
    span: u8,
    /// Offset within the read, before accounting for direct I/O padding.
    offset: u32,
}

/// Per-expert metadata. The block scales stay in their original checkpoint format.
#[derive(Clone, Copy, Default)]
struct Expert {
    /// Gate, up and down weights followed by their optional NVFP4 scales.
    parts: [Part; EXPERT_PARTS],
    /// Product of the input and weight tensor scales per projection.
    factor: [f32; 4],
}

/// The distinct operations that quantize inputs within one routed layer.
#[derive(Clone, Copy, Default, PartialEq)]
pub(super) struct InputScales {
    /// Scale shared by the gate and up projections.
    pub gate_up: f32,
    /// Scale applied after SwiGLU.
    pub down: f32,
}

/// Stored calibration for the routed experts. Only one layout is valid per checkpoint.
pub(super) enum ExpertScales {
    /// Resident FP32 block scale descriptors for all FP8 expert matrices.
    Fp8(Box<[Tensor]>),
    /// Per-layer activation scales. Weight block scales stream with each expert.
    Nvfp4(Box<[InputScales]>),
}

/// Descriptors kept alive across releases and reloads of the model weights.
pub(super) struct ExpertMetadata {
    /// Contiguous reads, grouped by layer and expert.
    pub spans: Box<[FileSpan]>,
    /// Number of reads needed by the most fragmented expert in each layer.
    pub counts: [i32; Q4_LAYERS],
    /// Fixed offsets and tensor scale factors for each expert.
    experts: Box<[Expert]>,
    /// Scale storage selected by the checkpoint format.
    pub scales: ExpertScales,
}

/// Reject incompatible packing before handing unchecked pointers to Metal.
pub(super) fn tensor(index: &TensorIndex, name: &str, dtype: u8, shape: &[usize]) -> Tensor {
    let t = index.get(name.as_bytes());
    if t.dtype != i32::from(dtype)
        || t.ndim as usize != shape.len()
        || !t.shape.iter().zip(shape).all(|(&a, &b)| a == b as i64)
    {
        die_msg(&format!(
            "qwen4: {name} expected type {} and shape {shape:?}, got {t:?}",
            char::from(dtype)
        ));
    }
    t
}

/// The native FP8 export uses a separate FP32 scale per 128 by 128 block.
pub(super) fn fp8_matrices(
    index: &TensorIndex,
    prefix: &str,
) -> ([Tensor; Q4_EXPERT_MATRICES], [Tensor; Q4_EXPERT_MATRICES]) {
    let w =
        PROJECTIONS.map(|(p, n, k)| tensor(index, &format!("{prefix}.{p}.weight"), b'8', &[n, k]));
    let s = PROJECTIONS.map(|(p, n, k)| {
        tensor(
            index,
            &format!("{prefix}.{p}.weight_scale_inv"),
            b'f',
            &[n / Q4_FP8_BLK, k / Q4_FP8_BLK],
        )
    });
    (w, s)
}

/// Merge only adjacent tensors sharing a file descriptor. One expert may cross shards.
fn coalesce(tensors: &[Tensor], spans: &mut [FileSpan], expert: &mut Expert) -> usize {
    let mut order: [usize; EXPERT_PARTS] = std::array::from_fn(|i| i);
    let order = &mut order[..tensors.len()];
    order.sort_unstable_by_key(|&i| (tensors[i].fd, tensors[i].off));
    let mut count = 0usize;
    for &i in order.iter() {
        let t = tensors[i];
        if !t.off.is_multiple_of(8) {
            die_msg(&format!(
                "qwen4: expert tensor offset {} is not 8-byte aligned",
                t.off
            ));
        }
        if count == 0
            || spans[count - 1].fd != t.fd
            || spans[count - 1].off + spans[count - 1].len != t.off
        {
            spans[count] = FileSpan {
                fd: t.fd,
                off: t.off,
                len: 0,
            };
            count += 1;
        }
        let span = &mut spans[count - 1];
        expert.parts[i] = Part {
            span: (count - 1) as u8,
            offset: span.len as u32,
        };
        span.len += t.size;
    }
    count
}

/// Group neighboring scalar reads so startup never issues thousands of tiny uncached reads.
fn load_scalars(mut scalars: Vec<(Tensor, usize)>) -> Vec<f32> {
    let mut values = vec![0.0; scalars.len()];
    scalars.sort_unstable_by_key(|(t, _)| (t.fd, t.off));
    for run in scalars.chunk_by(|(a, _), (b, _)| a.fd == b.fd && a.off + a.size == b.off) {
        let mut bytes = vec![0u8; run.len() * size_of::<f32>()];
        let contiguous = Tensor {
            size: bytes.len() as u64,
            ..run[0].0
        };
        contiguous.read_exact(&mut bytes);
        for (&word, &(_, i)) in bytes.as_chunks::<{ size_of::<f32>() }>().0.iter().zip(run) {
            let value = f32::from_le_bytes(word);
            if !value.is_finite() || value <= 0.0 {
                die_msg("qwen4: NVFP4 scales must be positive and finite");
            }
            values[i] = value;
        }
    }
    values
}

/// Validate every input scale before quantizing each group of activations just once.
fn set_factors(experts: &mut [Expert], scalars: &[f32]) -> Box<[InputScales]> {
    // Each matrix supplies an input scale followed by a weight scale.
    const PER_EXPERT: usize = Q4_EXPERT_MATRICES * 2;
    let mut inputs = vec![InputScales::default(); Q4_LAYERS];
    let (groups, tail) = scalars.as_chunks::<PER_EXPERT>();
    assert!(tail.is_empty() && groups.len() == experts.len());
    for (i, (expert, &[gate_in, gate_weight, up_in, up_weight, down_in, down_weight])) in
        experts.iter_mut().zip(groups).enumerate()
    {
        let layer = i / Q4_EXPERTS;
        let expected = InputScales {
            gate_up: gate_in,
            down: down_in,
        };
        if i.is_multiple_of(Q4_EXPERTS) {
            inputs[layer] = expected;
        }
        if up_in != gate_in || inputs[layer] != expected {
            die_msg(&format!(
                "qwen4: NVFP4 layer {layer} requires shared gate/up and down input scales"
            ));
        }
        let factors = [
            gate_in * gate_weight,
            up_in * up_weight,
            down_in * down_weight,
        ];
        if factors.iter().any(|f| !f.is_finite() || *f <= 0.0) {
            die_msg("qwen4: invalid combined NVFP4 scale");
        }
        expert.factor[..Q4_EXPERT_MATRICES].copy_from_slice(&factors);
    }
    inputs.into_boxed_slice()
}

impl ExpertMetadata {
    /// Record matrix locations and keep just the scale metadata needed between passes.
    pub fn load(index: &TensorIndex, format: ExpertFormat) -> Self {
        let mut spans =
            vec![FileSpan::default(); TOTAL_BACKBONE_EXPERTS * EXPERT_PARTS].into_boxed_slice();
        let mut experts = vec![Expert::default(); TOTAL_BACKBONE_EXPERTS].into_boxed_slice();
        let mut counts = [0; Q4_LAYERS];
        let mut fp8_scales = Vec::new();
        let mut scalars = Vec::new();
        for (flat, (expert, slot)) in experts
            .iter_mut()
            .zip(spans.as_chunks_mut::<EXPERT_PARTS>().0)
            .enumerate()
        {
            let layer = flat / Q4_EXPERTS;
            let id = flat % Q4_EXPERTS;
            let prefix = format!("model.language_model.layers.{layer}.mlp.experts.{id}");
            let count = match format {
                ExpertFormat::Fp8 => {
                    let (weights, scales) = fp8_matrices(index, &prefix);
                    fp8_scales.extend(scales);
                    coalesce(&weights, slot, expert)
                }
                ExpertFormat::Nvfp4 => {
                    let mut parts = [Tensor::default(); EXPERT_PARTS];
                    for (i, (proj, n, k)) in PROJECTIONS.into_iter().enumerate() {
                        let key = format!("{prefix}.{proj}");
                        parts[i] = tensor(index, &format!("{key}.weight"), b'u', &[n, k / 2]);
                        parts[i + Q4_EXPERT_MATRICES] = tensor(
                            index,
                            &format!("{key}.weight_scale"),
                            b'8',
                            &[n, k / Q4_NVFP4_GROUP],
                        );
                        for suffix in ["input_scale", "weight_scale_2"] {
                            let scalar = tensor(index, &format!("{key}.{suffix}"), b'f', &[]);
                            scalars.push((scalar, scalars.len()));
                        }
                    }
                    coalesce(&parts, slot, expert)
                }
            };
            counts[layer] = counts[layer].max(count as i32);
        }
        let scales = match format {
            ExpertFormat::Fp8 => ExpertScales::Fp8(fp8_scales.into_boxed_slice()),
            ExpertFormat::Nvfp4 => {
                ExpertScales::Nvfp4(set_factors(&mut experts, &load_scalars(scalars)))
            }
        };
        Self {
            spans,
            counts,
            experts,
            scales,
        }
    }

    /// Resolve offsets only after the store has assigned this expert a live slot.
    pub fn address(
        &self,
        flat: usize,
        base: u64,
        at: &[u32; EXPERT_PARTS],
        fp8_base: u64,
    ) -> Q4ExpertAddr {
        let expert = &self.experts[flat];
        let part = |i: usize| {
            let p = expert.parts[i];
            base + u64::from(at[usize::from(p.span)]) + u64::from(p.offset)
        };
        let scale = |i: usize| {
            if matches!(self.scales, ExpertScales::Nvfp4(_)) {
                part(i + Q4_EXPERT_MATRICES)
            } else {
                fp8_base + ((flat * Q4_EXPERT_MATRICES + i) * Q4_EXPERT_SCALE_BYTES) as u64
            }
        };
        Q4ExpertAddr {
            w_gate: part(0),
            w_up: part(1),
            w_down: part(2),
            s_gate: scale(0),
            s_up: scale(1),
            s_down: scale(2),
            factor: expert.factor,
        }
    }
}

/// ModelOpt stores all BF16 gate rows first, then all up rows per draft expert.
pub(super) fn bf16_draft_address(expert: usize, gate_up: u64, down: u64) -> Q4ExpertAddr {
    let matrix = (Q4_EXPERT_ELEMENTS * size_of::<u16>()) as u64;
    let gate = gate_up + 2 * expert as u64 * matrix;
    Q4ExpertAddr {
        w_gate: gate,
        w_up: gate + matrix,
        w_down: down + expert as u64 * matrix,
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The split between two safetensors shards can fall inside one expert.
    /// Layer 33, expert 48 of the ModelOpt export has precisely this split.
    #[test]
    fn gate_can_live_on_another_shard_from_down_and_up() {
        const WEIGHT: u64 = (Q4_HIDDEN * Q4_MOE_INTER / 2) as u64;
        const SCALE: u64 = (Q4_HIDDEN * Q4_MOE_INTER / Q4_NVFP4_GROUP) as u64;
        let make = |fd, off, size| Tensor {
            fd,
            off,
            size,
            ..Tensor::default()
        };
        let tensors = [
            make(3, 8, WEIGHT),
            make(4, 8 + WEIGHT, WEIGHT),
            make(4, 8, WEIGHT),
            make(3, 8 + 4 * WEIGHT, SCALE),
            make(4, 8 + 4 * WEIGHT + SCALE, SCALE),
            make(4, 8 + 4 * WEIGHT, SCALE),
        ];
        let mut spans = [FileSpan::default(); EXPERT_PARTS];
        let mut expert = Expert::default();
        assert_eq!(coalesce(&tensors, &mut spans, &mut expert), 4);
        assert_eq!(spans[2].len, 2 * WEIGHT);
        assert_eq!(spans[3].len, 2 * SCALE);
        for (p, t) in expert.parts.iter().zip(tensors) {
            let read = spans[usize::from(p.span)];
            assert_eq!(t.fd, read.fd);
            assert_eq!(read.off + u64::from(p.offset), t.off);
            assert!(u64::from(p.offset) + t.size <= read.len);
        }
    }

    /// The third projection lives in a separate BF16 tensor and does not use scales.
    #[test]
    fn draft_addresses_preserve_gate_up_and_down_slices() {
        let matrix = (Q4_HIDDEN * Q4_MOE_INTER * 2) as u64;
        let (gu, d) = (1u64 << 33, 1u64 << 35);
        let id = Q4_EXPERTS - 1;
        let ptr = bf16_draft_address(id, gu, d);
        assert_eq!(ptr.w_gate, gu + matrix * 2 * id as u64);
        assert_eq!(ptr.w_up + matrix, gu + matrix * 2 * Q4_EXPERTS as u64);
        assert_eq!(ptr.w_down + matrix, d + matrix * Q4_EXPERTS as u64);
        assert_eq!([ptr.s_gate, ptr.s_up, ptr.s_down], [0; 3]);
    }

    /// Check the complete NVIDIA index, including all cross-file read offsets.
    #[test]
    #[ignore = "requires a local Qwen4 NVFP4 checkpoint"]
    fn nvfp4_checkpoint_read_plan() {
        use crate::engine::safetensors::{tensor_index_close, tensor_index_open};
        use std::ffi::CString;
        let dir =
            CString::new(std::env::var("EREMITE_QWEN4_MODEL").expect("NVFP4 checkpoint")).unwrap();
        // SAFETY: The directory is NUL-terminated and the index outlives its descriptors.
        let raw = unsafe { tensor_index_open(dir.as_ptr()) };
        // SAFETY: Opening the index either returns a valid pointer or reports a fatal error.
        let index = unsafe { &*raw };
        let meta = ExpertMetadata::load(index, ExpertFormat::Nvfp4);
        let mut split = Vec::new();
        for (i, expert) in meta.experts.iter().enumerate() {
            let (layer, id) = (i / Q4_EXPERTS, i % Q4_EXPERTS);
            let spans = &meta.spans[i * EXPERT_PARTS..][..meta.counts[layer] as usize];
            if spans.iter().any(|s| s.len != 0 && s.fd != spans[0].fd) {
                split.push((layer, id));
            }
            // Sample scale pairs at each layer boundary and every split expert.
            if id == 0 || split.last() == Some(&(layer, id)) {
                for (j, (proj, _, _)) in PROJECTIONS.iter().enumerate() {
                    let read = |suffix: &str| {
                        let mut bytes = [0; size_of::<f32>()];
                        let name = format!(
                            "model.language_model.layers.{layer}.mlp.experts.{id}.{proj}.{suffix}"
                        );
                        index.get(name.as_bytes()).read_exact(&mut bytes);
                        f32::from_le_bytes(bytes)
                    };
                    assert_eq!(
                        expert.factor[j],
                        read("weight_scale_2") * read("input_scale")
                    );
                }
            }
            for (part, loc) in expert.parts.iter().enumerate() {
                let proj = PROJECTIONS[part % Q4_EXPERT_MATRICES].0;
                let suffix = if part < Q4_EXPERT_MATRICES {
                    "weight"
                } else {
                    "weight_scale"
                };
                let t = index.get(
                    format!("model.language_model.layers.{layer}.mlp.experts.{id}.{proj}.{suffix}")
                        .as_bytes(),
                );
                let span = spans[usize::from(loc.span)];
                assert_eq!(span.fd, t.fd);
                assert_eq!(span.off + u64::from(loc.offset), t.off);
                assert!(u64::from(loc.offset) + t.size <= span.len);
            }
        }
        println!(
            "{} expert layouts validated. Split shard experts {split:?}",
            meta.experts.len()
        );
        // SAFETY: No access to the borrowed index or descriptors follows.
        unsafe { tensor_index_close(raw) };
    }
}
