//! Configuration validation, named architecture constants, and Metal kernel
//! parameter structures for Qwen4-35B-A3B (`qwen4_moe`).

use std::fs;
use std::path::Path;

use serde_json::Value;

use crate::base::die_msg;

/// Model hidden dimension (`text_config.hidden_size`).
pub const Q4_HIDDEN: usize = 2048;
/// Number of hyper-connection residual streams (`text_config.hc_count`).
pub const Q4_HC: usize = 4;
/// Total hyper-connection width (`4 * 2048`).
pub const Q4_HC_HIDDEN: usize = Q4_HIDDEN * Q4_HC;
/// Hyper-connection low-rank bottleneck dimension (`text_config.hc_lowrank`).
pub const Q4_HC_RANK: usize = 256;
/// Total text decoder layers (`text_config.num_hidden_layers`).
pub const Q4_LAYERS: usize = 40;
/// Number of Gated DeltaNet (`linear_attention`) layers.
pub const Q4_GDN_LAYERS: usize = 30;
/// Number of QSA sparse (`full_attention`) layers.
pub const Q4_QSA_LAYERS: usize = 10;
/// Interval between consecutive QSA full-attention layers.
pub const Q4_FULL_ATTN_INTERVAL: usize = 4;
/// Zero-based decoder layer hosting the per-layer n-gram embedding (`ple_layer_ids = [2]`).
pub const Q4_PLE_LAYER: usize = 1;
/// One-based layer identifier reported by `text_config.ple_layer_ids`.
pub const Q4_PLE_LAYER_ID_ONE_BASED: i64 = 2;
/// Vocabulary size (`text_config.vocab_size`).
pub const Q4_VOCAB: usize = 248_320;
/// Default end-of-text token ID used by PLE segment resets (`<|endoftext|>`).
pub const Q4_EOS_ID: i32 = 248_044;
/// Turn-start special token ID (`<|im_start|>`).
pub const Q4_IM_START_ID: i32 = 248_045;
/// Turn-end special token ID (`<|im_end|>`).
pub const Q4_IM_END_ID: i32 = 248_046;
/// Vision span start token ID (`<|vision_start|>`).
pub const Q4_VISION_START_ID: i32 = 248_053;
/// Vision span end token ID (`<|vision_end|>`).
pub const Q4_VISION_END_ID: i32 = 248_054;
/// Image patch placeholder token ID (`<|image_pad|>`).
pub const Q4_IMAGE_PAD_ID: i32 = 248_056;
/// Video patch placeholder token ID (`<|video_pad|>`).
pub const Q4_VIDEO_PAD_ID: i32 = 248_057;
/// Reasoning start token ID (`<think>`).
pub const Q4_THINK_START_ID: i32 = 248_068;
/// Reasoning end token ID (`</think>`).
pub const Q4_THINK_END_ID: i32 = 248_069;
/// Gated DeltaNet query/key head count.
pub const Q4_GDN_KH: usize = 16;
/// Gated DeltaNet value head count.
pub const Q4_GDN_VH: usize = 32;
/// Gated DeltaNet per-head dimension.
pub const Q4_GDN_HD: usize = 128;
/// Gated DeltaNet concatenated key/query width (`16 * 128`).
pub const Q4_GDN_K_DIM: usize = Q4_GDN_KH * Q4_GDN_HD;
/// Gated DeltaNet value projection width (`32 * 128`).
pub const Q4_GDN_V_DIM: usize = Q4_GDN_VH * Q4_GDN_HD;
/// Gated DeltaNet causal conv1d channel width (`Q + K + V = 8192`).
pub const Q4_GDN_CONV_DIM: usize = Q4_GDN_K_DIM * 2 + Q4_GDN_V_DIM;
/// Gated DeltaNet causal conv1d kernel width.
pub const Q4_GDN_CONV_K: usize = 4;
/// Gated DeltaNet retained convolution history rows (`k - 1`).
pub const Q4_GDN_STATE_K: usize = Q4_GDN_CONV_K - 1;
/// Gated DeltaNet chunk size used by WY/UT prefill scan.
pub const Q4_GDN_CHUNK: usize = 64;
/// QSA query head count.
pub const Q4_ATTN_QH: usize = 16;
/// QSA key/value head count.
pub const Q4_ATTN_KVH: usize = 2;
/// QSA per-head dimension.
pub const Q4_ATTN_HD: usize = 256;
/// QSA combined query output width (`16 * 256`).
pub const Q4_ATTN_Q_DIM: usize = Q4_ATTN_QH * Q4_ATTN_HD;
/// QSA interleaved query-plus-gate projection width (`16 * 512`).
pub const Q4_ATTN_QG_DIM: usize = Q4_ATTN_Q_DIM * 2;
/// QSA key or value projection width (`2 * 256`).
pub const Q4_ATTN_KV_DIM: usize = Q4_ATTN_KVH * Q4_ATTN_HD;
/// Partial rotary dimension (`0.25 * 256`).
pub const Q4_ROPE_DIM: usize = 64;
/// Number of rotary frequency pairs (`64 / 2`).
pub const Q4_ROPE_HALF: usize = Q4_ROPE_DIM / 2;
/// Text RoPE base frequency (`text_config.rope_parameters.rope_theta`).
pub const Q4_ROPE_THETA: f64 = 10_000_000.0;
/// QSA sparse indexer query head count.
pub const Q4_IDX_QH: usize = 4;
/// QSA sparse indexer key head count.
pub const Q4_IDX_KVH: usize = 1;
/// QSA sparse indexer per-head dimension.
pub const Q4_IDX_HD: usize = 128;
/// QSA fused indexer query-plus-key projection width (`(4 + 1) * 128`).
pub const Q4_IDX_QK_DIM: usize = (Q4_IDX_QH + Q4_IDX_KVH) * Q4_IDX_HD;
/// Number of tokens averaged into one compressed indexer key group.
pub const Q4_IDX_GROUP: usize = 4;
/// Sparse indexer token budget (`text_config.indexer_budget`).
pub const Q4_IDX_BUDGET_TOKENS: usize = 2048;
/// Sparse indexer group budget (`2048 / 4`).
pub const Q4_IDX_BUDGET_GROUPS: usize = Q4_IDX_BUDGET_TOKENS / Q4_IDX_GROUP;
/// Token positions stored inside one combined `K + V + IK` KV page.
pub const Q4_KV_PAGE_TOKENS: usize = 256;
/// Compressed block-4 indexer groups stored inside one KV page (`256 / 4`).
pub const Q4_KV_PAGE_GROUPS: usize = Q4_KV_PAGE_TOKENS / Q4_IDX_GROUP;
/// Byte width of one token's BF16 keys (or values) across both KV heads.
pub const Q4_KV_ROW_BYTES: usize = Q4_ATTN_KV_DIM * core::mem::size_of::<u16>();
/// Byte width of one compressed BF16 indexer key row.
pub const Q4_IK_ROW_BYTES: usize = Q4_IDX_HD * core::mem::size_of::<u16>();
/// Byte offset of `V` inside one combined KV page (`256 KiB`).
pub const Q4_KV_V_BYTE_OFF: usize = Q4_KV_PAGE_TOKENS * Q4_KV_ROW_BYTES;
/// Byte offset of `IK` inside one combined KV page (`512 KiB`).
pub const Q4_KV_IK_BYTE_OFF: usize = Q4_KV_V_BYTE_OFF * 2;
/// BF16 element offset of `IK` inside one BF16 combined KV page (`262,144` bfloats).
pub const Q4_KV_IK_BF_OFF: usize = Q4_KV_IK_BYTE_OFF / core::mem::size_of::<u16>();
/// Total byte length of one combined `K + V + IK` KV page (`528 KiB`, 33 × 16 KiB).
pub const Q4_KV_PAGE_BYTES: usize = Q4_KV_IK_BYTE_OFF + Q4_KV_PAGE_GROUPS * Q4_IK_ROW_BYTES;
/// Byte width of one token's FP8 E4M3 keys or values across both KV heads (`512 B`, 256-byte aligned per head).
pub const Q4_KV_FP8_ROW_BYTES: usize = Q4_ATTN_KV_DIM;
/// Byte width of one token's paired FP16 per-head `(K, V)` scale row (`4 x half = 8 B`).
pub const Q4_KV_FP8_SCALES_ROW_BYTES: usize = Q4_ATTN_KVH * 2 * core::mem::size_of::<u16>();
/// Byte offset of FP8 `V` codes inside one FP8 combined KV page (`128 KiB`).
pub const Q4_KV_FP8_V_BYTE_OFF: usize = Q4_KV_PAGE_TOKENS * Q4_KV_FP8_ROW_BYTES;
/// Byte offset of BF16 `IK` inside one FP8 combined KV page (`256 KiB`, 16 KiB aligned).
pub const Q4_KV_FP8_IK_BYTE_OFF: usize = Q4_KV_FP8_V_BYTE_OFF * 2;
/// BF16 element offset of `IK` inside one FP8 combined KV page (`131,072` bfloats).
pub const Q4_KV_FP8_IK_BF_OFF: usize = Q4_KV_FP8_IK_BYTE_OFF / core::mem::size_of::<u16>();
/// Byte offset of paired FP16 `(K, V)` per-head scales inside one FP8 combined KV page (`272 KiB`).
pub const Q4_KV_FP8_SCALES_BYTE_OFF: usize =
    Q4_KV_FP8_IK_BYTE_OFF + Q4_KV_PAGE_GROUPS * Q4_IK_ROW_BYTES;
/// Total raw byte length of one FP8 combined `K + V + IK + scales` KV page (`274 KiB`, rounded to 18 × 16 KiB).
pub const Q4_KV_FP8_PAGE_BYTES: usize =
    Q4_KV_FP8_SCALES_BYTE_OFF + Q4_KV_PAGE_TOKENS * Q4_KV_FP8_SCALES_ROW_BYTES;
/// Number of routed experts per MoE layer.
pub const Q4_EXPERTS: usize = 256;
/// Active routed experts chosen per token.
pub const Q4_TOPK: usize = 8;
/// Routed expert intermediate width.
pub const Q4_MOE_INTER: usize = 512;
/// Shared expert intermediate width.
pub const Q4_SHARED_INTER: usize = 512;
/// FP8 E4M3 quantization block edge (`[128, 128]`).
pub const Q4_FP8_BLK: usize = 128;
/// Number of values per expert matrix before packing.
pub const Q4_EXPERT_ELEMENTS: usize = Q4_MOE_INTER * Q4_HIDDEN;
/// Byte size of one FP8 expert weight matrix.
pub const Q4_EXPERT_WEIGHT_BYTES: usize = Q4_EXPERT_ELEMENTS;
/// Number of FP32 block scales per routed expert matrix (`4 * 16 = 64`).
pub const Q4_EXPERT_SCALE_ELEMS: usize = (Q4_MOE_INTER / Q4_FP8_BLK) * (Q4_HIDDEN / Q4_FP8_BLK);
/// Byte size of one routed expert matrix's FP32 block scale tensor (`256` bytes).
pub const Q4_EXPERT_SCALE_BYTES: usize = Q4_EXPERT_SCALE_ELEMS * core::mem::size_of::<f32>();
/// Number of weight matrices per routed expert (`gate`, `up`, `down`).
pub const Q4_EXPERT_MATRICES: usize = 3;
/// Maximum n-gram order hashed by PLE (`text_config.ngram_size`).
pub const Q4_PLE_NGRAM_SIZE: usize = 3;
/// Prior token IDs kept between steps for PLE n-gram hashing (`ngram_size - 1`).
pub const Q4_PLE_CONTEXT_LEN: usize = Q4_PLE_NGRAM_SIZE - 1;
/// Hash heads per n-gram order (`bigram` and `trigram`).
pub const Q4_PLE_HEADS_PER_NGRAM: usize = 8;
/// Total PLE hash heads (`2 * 8 = 16`).
pub const Q4_PLE_HEADS: usize = (Q4_PLE_NGRAM_SIZE - 1) * Q4_PLE_HEADS_PER_NGRAM;
/// FP8 elements stored per PLE embedding row (`2048 / 16 = 128`).
pub const Q4_PLE_HEAD_DIM: usize = Q4_HIDDEN / Q4_PLE_HEADS;
/// Total PLE embedding shard tensors (`text_config.split_ngram_parts`).
pub const Q4_PLE_SHARDS: usize = 128;
/// PLE causal depthwise convolution kernel width.
pub const Q4_PLE_CONV_K: usize = 4;
/// PLE causal depthwise convolution dilation (`ngram_size`).
pub const Q4_PLE_CONV_D: usize = Q4_PLE_NGRAM_SIZE;
/// PLE retained causal convolution state rows (`(4 - 1) * 3 = 9`).
pub const Q4_PLE_STATE_LEN: usize = (Q4_PLE_CONV_K - 1) * Q4_PLE_CONV_D;
/// RMSNorm epsilon (`text_config.rms_norm_eps`).
pub const Q4_RMS_EPS: f32 = 1e-6;
/// Maximum sequences decoded together in one batched decode pass.
pub const Q4_MAX_BATCH_ROWS: usize = 8;
/// Maximum speculative draft proposals per pass declared on `ModelFamily`.
pub const Q4_MAX_DRAFTS: usize = 8;
/// Maximum verification rows per pass (`1` target + up to `15` lookup drafts).
pub const Q4_MAX_VERIFY: usize = crate::limits::MAX_VERIFY_ROWS;
/// Default prompt prefill chunk length in tokens.
pub const Q4_PREFILL_CHUNK: usize = 512;
/// Maximum split-K attention partitions used during decode and verification.
pub const Q4_MAX_ATTN_PARTS: usize = 16;
/// Row-count cutoff at or below which Gated DeltaNet runs the register-resident sequential kernel.
pub const Q4_GDN_SEQ_MAX_ROWS: usize = 32;
/// Maximum token-expert pairs grouped into one cooperative `matmul2d` MoE tile.
pub const Q4_MOE_MM_TILE: usize = 64;
/// Maximum checkpoint sequence length (`text_config.max_position_embeddings`).
pub const Q4_MAX_CTX_CAP: i32 = 1_048_576;
/// Default sequence context limit when callers omit `--ctx`.
pub const Q4_DEFAULT_CTX: i32 = 262_144;
/// Number of distinct stop token IDs (`<|im_end|>`, `<|endoftext|>`).
pub const Q4_STOP_TOKEN_COUNT: usize = 2;
/// Canonical stop token IDs terminating assistant generation.
pub const Q4_STOP_TOKENS: [i32; Q4_STOP_TOKEN_COUNT] = [Q4_IM_END_ID, Q4_EOS_ID];
/// Vision encoder transformer depth (`vision_config.depth`).
pub const Q4_VIS_DEPTH: usize = 27;
/// Vision encoder embedding width (`vision_config.hidden_size`).
pub const Q4_VIS_DIM: usize = 1152;
/// Vision encoder MLP width (`vision_config.intermediate_size`).
pub const Q4_VIS_INTER: usize = 4304;
/// Vision encoder attention head count (`vision_config.num_heads`).
pub const Q4_VIS_HEADS: usize = 16;
/// Vision encoder patch edge in pixels (`vision_config.patch_size`).
pub const Q4_VIS_PATCH: usize = 16;
/// Vision encoder temporal patch stride in frames (`vision_config.temporal_patch_size`).
pub const Q4_VIS_TEMPORAL: usize = 2;
/// Vision encoder spatial merge factor (`vision_config.spatial_merge_size`).
pub const Q4_VIS_MERGE: usize = 2;
/// Serialized state part and snapshot format version for Qwen4.
pub const Q4_STATE_VERSION: i32 = 1;

/// Number of E2M1 values sharing one E4M3 scale.
pub const Q4_NVFP4_GROUP: usize = 16;

/// Routed weight and draft formats validated before loading the checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertFormat {
    /// FP8 matrices with 128 by 128 FP32 scales, including the draft head.
    Fp8,
    /// NVIDIA ModelOpt FP4 weights and activations, with a BF16 draft head.
    Nvfp4,
}

impl ExpertFormat {
    /// Accept only the two handled tensor layouts. Dense projections must stay BF16.
    fn parse(config: Option<&Value>) -> Result<Self, &'static str> {
        // Preserve the FP8 default for configurations without this field. Tensor checks still apply.
        let Some(qc) = config else {
            return Ok(Self::Fp8);
        };
        match qc["quant_method"].as_str() {
            Some("fp8") => {
                let size = qc["weight_block_size"].as_array();
                if size.is_none_or(|a| {
                    a.len() != 2 || a.iter().any(|x| x.as_u64() != Some(Q4_FP8_BLK as u64))
                }) {
                    return Err("qwen4 config expects fp8 weight_block_size == [128, 128]");
                }
                Ok(Self::Fp8)
            }
            Some("modelopt") if qc["quant_algo"] == "MIXED_PRECISION" => {
                let layers = qc["quantized_layers"]
                    .as_object()
                    .ok_or("qwen4 missing ModelOpt layer formats")?;
                let groups = qc["config_groups"]
                    .as_object()
                    .ok_or("qwen4 missing ModelOpt quantization groups")?;
                let ple = format!(
                    "model.language_model.layers.{Q4_PLE_LAYER}.ple.ple_embedding.ngram_embedding"
                );
                if layers.len() != Q4_LAYERS + 1
                    || qc["quantized_layers"][&ple]["quant_algo"] != "FP8"
                {
                    return Err("qwen4 expects only NVFP4 experts and an FP8 n-gram table");
                }
                for layer in 0..Q4_LAYERS {
                    let name = format!("model.language_model.layers.{layer}.mlp.experts");
                    let entry = &qc["quantized_layers"][&name];
                    let group = groups
                        .values()
                        .find(|group| {
                            group["targets"]
                                .as_array()
                                .is_some_and(|targets| targets.iter().any(|v| v == &name))
                        })
                        .ok_or("qwen4 missing ModelOpt expert group")?;
                    if entry["quant_algo"] != "NVFP4"
                        || entry["group_size"] != Q4_NVFP4_GROUP
                        || ["weights", "input_activations"].iter().any(|&key| {
                            let q = &group[key];
                            q["num_bits"] != 4
                                || q["type"] != "float"
                                || q["group_size"] != Q4_NVFP4_GROUP
                                || q["dynamic"] != false
                        })
                    {
                        return Err(
                            "qwen4 expects static ModelOpt NVFP4 weights and activations in groups of 16",
                        );
                    }
                }
                Ok(Self::Nvfp4)
            }
            _ => Err("qwen4 supports FP8 or ModelOpt mixed-precision NVFP4 checkpoints"),
        }
    }
}

/// Validated metadata parsed from a Qwen4-35B-A3B checkpoint `config.json`.
#[derive(Clone, Debug)]
pub struct Qwen4Config {
    /// Routing kernels and draft weight layout for this checkpoint.
    pub expert_format: ExpertFormat,
    /// Maximum supported position length from `text_config.max_position_embeddings`.
    pub max_position_embeddings: i32,
    /// End-of-text token ID used to reset PLE n-gram segments.
    pub eos_token_id: i32,
    /// RMSNorm epsilon from `text_config.rms_norm_eps`.
    pub rms_norm_eps: f32,
    /// RoPE base frequency from `text_config.rope_parameters.rope_theta`.
    pub rope_theta: f64,
    /// Number of MTP draft layers declared in `text_config.mtp_num_hidden_layers`.
    pub mtp_layers: usize,
    /// True when `vision_config` is present and `language_model_only` is false.
    pub has_vision: bool,
    /// True when decoder layer `i` is QSA (`full_attention`); false for Gated DeltaNet.
    pub is_qsa: [bool; Q4_LAYERS],
    /// Maps decoder layer `i` to its Gated DeltaNet index (`0..30`), or `u8::MAX`.
    pub gdn_idx: [u8; Q4_LAYERS],
    /// Maps decoder layer `i` to its QSA attention index (`0..10`), or `u8::MAX`.
    pub qsa_idx: [u8; Q4_LAYERS],
    /// Image placeholder token ID (`248056`).
    pub image_token_id: i32,
    /// Video placeholder token ID (`248057`).
    pub video_token_id: i32,
}

/// Reads a required integer field from JSON object `obj`, terminating with context on mismatch.
fn req_i64(obj: &Value, key: &str, expected: i64) {
    let got = obj
        .get(key)
        .and_then(Value::as_i64)
        .unwrap_or_else(|| die_msg(&format!("qwen4 config missing integer {key}")));
    if got != expected {
        die_msg(&format!("qwen4 config {key}={got}, expected {expected}"));
    }
}

/// Reads an optional integer field that must equal `expected` when present.
fn opt_i64(obj: &Value, key: &str, expected: i64) {
    if let Some(got) = obj.get(key).and_then(Value::as_i64)
        && got != expected
    {
        die_msg(&format!("qwen4 config {key}={got}, expected {expected}"));
    }
}

impl Qwen4Config {
    /// Parses and validates `dir/config.json` against the compiled Qwen4-35B-A3B layout.
    pub fn load(dir: &Path) -> Self {
        let path = dir.join("config.json");
        let text = fs::read_to_string(&path)
            .unwrap_or_else(|err| die_msg(&format!("cannot read {}: {err}", path.display())));
        let root: Value = serde_json::from_str(&text)
            .unwrap_or_else(|err| die_msg(&format!("invalid JSON in {}: {err}", path.display())));

        let model_type = root
            .get("model_type")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if model_type != "qwen4_moe" {
            die_msg(&format!(
                "qwen4 config model_type={model_type}, expected qwen4_moe"
            ));
        }

        let tc = root
            .get("text_config")
            .unwrap_or_else(|| die_msg("qwen4 config missing text_config"));
        req_i64(tc, "hidden_size", Q4_HIDDEN as i64);
        req_i64(tc, "hc_count", Q4_HC as i64);
        req_i64(tc, "hc_lowrank", Q4_HC_RANK as i64);
        req_i64(tc, "num_hidden_layers", Q4_LAYERS as i64);
        req_i64(tc, "vocab_size", Q4_VOCAB as i64);
        req_i64(tc, "num_attention_heads", Q4_ATTN_QH as i64);
        req_i64(tc, "num_key_value_heads", Q4_ATTN_KVH as i64);
        req_i64(tc, "head_dim", Q4_ATTN_HD as i64);
        req_i64(tc, "linear_num_key_heads", Q4_GDN_KH as i64);
        req_i64(tc, "linear_num_value_heads", Q4_GDN_VH as i64);
        req_i64(tc, "linear_key_head_dim", Q4_GDN_HD as i64);
        req_i64(tc, "linear_value_head_dim", Q4_GDN_HD as i64);
        req_i64(tc, "linear_conv_kernel_dim", Q4_GDN_CONV_K as i64);
        req_i64(tc, "indexer_n_heads", Q4_IDX_QH as i64);
        req_i64(tc, "indexer_kv_heads", Q4_IDX_KVH as i64);
        req_i64(tc, "indexer_head_dim", Q4_IDX_HD as i64);
        req_i64(tc, "indexer_compress_ratio", Q4_IDX_GROUP as i64);
        req_i64(tc, "indexer_budget", Q4_IDX_BUDGET_TOKENS as i64);
        req_i64(tc, "num_experts", Q4_EXPERTS as i64);
        req_i64(tc, "num_experts_per_tok", Q4_TOPK as i64);
        req_i64(tc, "moe_intermediate_size", Q4_MOE_INTER as i64);
        req_i64(
            tc,
            "shared_expert_intermediate_size",
            Q4_SHARED_INTER as i64,
        );
        req_i64(tc, "ngram_size", Q4_PLE_NGRAM_SIZE as i64);
        req_i64(tc, "heads_per_ngram", Q4_PLE_HEADS_PER_NGRAM as i64);
        req_i64(tc, "ple_embed_dim", Q4_HIDDEN as i64);
        req_i64(tc, "ple_conv_kernel_size", Q4_PLE_CONV_K as i64);
        req_i64(tc, "split_ngram_parts", Q4_PLE_SHARDS as i64);
        opt_i64(tc, "full_attention_interval", Q4_FULL_ATTN_INTERVAL as i64);

        let gate_type = tc
            .get("output_gate_type")
            .and_then(Value::as_str)
            .unwrap_or("sigmoid");
        if gate_type != "sigmoid" {
            die_msg(&format!(
                "qwen4 config output_gate_type={gate_type}, expected sigmoid"
            ));
        }

        if tc.get("norm_topk_prob").and_then(Value::as_bool) == Some(false) {
            die_msg("qwen4 config norm_topk_prob=false is unsupported");
        }
        if tc.get("tie_word_embeddings").and_then(Value::as_bool) == Some(true) {
            die_msg("qwen4 config tie_word_embeddings=true is unsupported");
        }

        let ple_ids = tc
            .get("ple_layer_ids")
            .and_then(Value::as_array)
            .unwrap_or_else(|| die_msg("qwen4 config missing ple_layer_ids"));
        if ple_ids.len() != 1 || ple_ids[0].as_i64() != Some(Q4_PLE_LAYER_ID_ONE_BASED) {
            die_msg("qwen4 config expects ple_layer_ids == [2]");
        }

        let expert_format = ExpertFormat::parse(root.get("quantization_config"))
            .unwrap_or_else(|error| die_msg(error));

        let layer_types = tc
            .get("layer_types")
            .and_then(Value::as_array)
            .unwrap_or_else(|| die_msg("qwen4 config missing layer_types"));
        if layer_types.len() != Q4_LAYERS {
            die_msg(&format!(
                "qwen4 config layer_types length {}, expected {Q4_LAYERS}",
                layer_types.len()
            ));
        }
        let mut is_qsa = [false; Q4_LAYERS];
        let mut gdn_idx = [u8::MAX; Q4_LAYERS];
        let mut qsa_idx = [u8::MAX; Q4_LAYERS];
        let mut ngdn = 0usize;
        let mut nqsa = 0usize;
        for (i, entry) in layer_types.iter().enumerate() {
            match entry.as_str() {
                Some("linear_attention") => {
                    gdn_idx[i] = ngdn as u8;
                    ngdn += 1;
                }
                Some("full_attention") => {
                    is_qsa[i] = true;
                    qsa_idx[i] = nqsa as u8;
                    nqsa += 1;
                }
                other => die_msg(&format!("qwen4 layer {i} unsupported type {other:?}")),
            }
        }
        if ngdn != Q4_GDN_LAYERS || nqsa != Q4_QSA_LAYERS {
            die_msg(&format!(
                "qwen4 expects {Q4_GDN_LAYERS} GDN and {Q4_QSA_LAYERS} QSA layers, got {ngdn} and {nqsa}"
            ));
        }

        let max_pos = tc
            .get("max_position_embeddings")
            .and_then(Value::as_i64)
            .unwrap_or(Q4_MAX_CTX_CAP as i64)
            .clamp(1, Q4_MAX_CTX_CAP as i64) as i32;
        let eos_token_id = tc
            .get("eos_token_id")
            .and_then(Value::as_i64)
            .unwrap_or(Q4_EOS_ID as i64) as i32;
        let rms_norm_eps = tc
            .get("rms_norm_eps")
            .and_then(Value::as_f64)
            .unwrap_or(Q4_RMS_EPS as f64) as f32;
        let rope_theta = tc
            .get("rope_parameters")
            .and_then(|rp| rp.get("rope_theta"))
            .and_then(Value::as_f64)
            .unwrap_or(Q4_ROPE_THETA);
        let mtp_layers = tc
            .get("mtp_num_hidden_layers")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
        let lang_only = root
            .get("language_model_only")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let has_vision = !lang_only && root.get("vision_config").is_some_and(Value::is_object);
        let image_token_id = root
            .get("image_token_id")
            .and_then(Value::as_i64)
            .unwrap_or(Q4_IMAGE_PAD_ID as i64) as i32;
        let video_token_id = root
            .get("video_token_id")
            .and_then(Value::as_i64)
            .unwrap_or(Q4_VIDEO_PAD_ID as i64) as i32;

        Self {
            expert_format,
            max_position_embeddings: max_pos,
            eos_token_id,
            rms_norm_eps,
            rope_theta,
            mtp_layers,
            has_vision,
            is_qsa,
            gdn_idx,
            qsa_idx,
            image_token_id,
            video_token_id,
        }
    }
}

/// Shared matrix-vector parameter block matching `MV` in `core/kernels/kernels.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MvParam {
    /// Output row count.
    pub n: u32,
    /// Input reduction column count.
    pub k: u32,
    /// Rows sharing one input slice (`n` when ungrouped).
    pub group_rows: u32,
    /// Input column offset between groups (`0` when ungrouped).
    pub group_k: u32,
    /// Non-zero rounds output floats to BF16 precision.
    pub round: u32,
    /// Simdgroups splitting each 4-row tile (`1`, `2`, `4`, or `8`).
    pub split: u32,
}

/// Shared multi-row matrix-vector parameter block matching `MVM` in `core/kernels/kernels.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MvmParam {
    /// Base matrix-vector geometry and rounding flags.
    pub mv: MvParam,
    /// Number of input rows (`1..=8`).
    pub m: u32,
    /// Input row stride in floats.
    pub lda: u32,
    /// Output row stride in floats.
    pub ldy: u32,
}

/// Shared BF16 matrix-matrix parameter block matching `MM` in `core/kernels/kernels.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MmParam {
    /// Input row count.
    pub m: u32,
    /// Output column count.
    pub n: u32,
    /// Reduction width in elements.
    pub k: u32,
    /// Non-zero rounds output floats to BF16 precision.
    pub round: u32,
    /// Input row stride in floats.
    pub lda: u32,
    /// Output row stride in floats.
    pub ldy: u32,
}

/// Row-count and output-stride pair passed to fused `mv_bf16_2` / `mv_bf16_3` dispatches.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct FusedRowDesc {
    /// Output rows for this projection.
    pub rows: u32,
    /// Output row stride in floats for this projection.
    pub ldy: u32,
}

/// Parameter block for `q4_embed_repeat`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q4EmbedParam {
    /// Number of token rows.
    pub rows: u32,
    /// Hidden width per stream.
    pub dim: u32,
    /// Number of repeated residual streams.
    pub hc: u32,
}

/// Parameter block for `q4_scatter_vision`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q4VisionScatterParam {
    /// Number of vision feature rows scattered into the prompt.
    pub count: u32,
    /// Hidden width per stream.
    pub dim: u32,
    /// Number of residual streams.
    pub hc: u32,
}

/// Parameter block for `q4_rmsnorm_grouped`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q4NormParam {
    /// Number of token rows.
    pub rows: u32,
    /// Elements per normalization group.
    pub group_size: u32,
    /// Independent groups per row.
    pub groups: u32,
    /// Variance epsilon.
    pub eps: f32,
}

/// Parameter block for `q4_hc_silu_scale`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q4HcScaleParam {
    /// Number of token rows.
    pub rows: u32,
    /// Bottleneck rank width.
    pub rank: u32,
    /// Number of residual streams.
    pub hc: u32,
    /// Non-zero when residual injection gates are populated.
    pub has_inject: u32,
}

/// Parameter block for hyper-connection mixing and residual injection kernels.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q4HcMixParam {
    /// Number of token rows.
    pub rows: u32,
    /// Hidden width per stream.
    pub dim: u32,
    /// Number of residual streams.
    pub hc: u32,
}

/// Parameter block for `q4_ple_dequant`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q4PleDequantParam {
    /// Total FP8 codes to dequantize.
    pub count: u32,
    /// Scalar dequantization multiplier read from the checkpoint.
    pub scale: f32,
}

/// Parameter block for `q4_ple_gate`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q4PleGateParam {
    /// Number of token rows.
    pub rows: u32,
    /// Hidden width per stream.
    pub dim: u32,
    /// Number of residual streams.
    pub hc: u32,
}

/// Parameter block for `q4_ple_conv_add`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q4PleConvParam {
    /// Number of token rows.
    pub rows: u32,
    /// Convolution channel count.
    pub channels: u32,
    /// Non-zero for batched single-token decode mode.
    pub is_batch: u32,
    /// Non-zero to write updated convolution history back to state.
    pub write_state: u32,
}

/// Parameter block for `q4_gdn_conv_silu`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q4GdnConvParam {
    /// Number of token rows.
    pub rows: u32,
    /// Convolution channel count.
    pub channels: u32,
    /// Non-zero for batched single-token decode mode.
    pub is_batch: u32,
    /// Non-zero to write updated convolution history back to state.
    pub write_state: u32,
}

/// Parameter block for `q4_gdn_recurrent_decode`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q4GdnDecodeParam {
    /// Number of sequences in the batch.
    pub rows: u32,
    /// Non-zero to write updated recurrent state.
    pub write_state: u32,
}

/// Parameter block for `q4_gdn_recurrent_seq`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q4GdnVerifyParam {
    /// Number of sequential tokens processed.
    pub rows: u32,
    /// Non-zero to write updated recurrent state.
    pub write_state: u32,
}

/// Parameter block for `q4_gdn_chunk_prep` and `q4_gdn_chunk_scan`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q4GdnChunkParam {
    /// Sequence length in tokens.
    pub seq_len: u32,
    /// Number of 64-token chunks.
    pub num_chunks: u32,
    /// Non-zero to write updated recurrent state.
    pub write_state: u32,
}

/// Parameter block for `q4_gdn_norm_sigmoid`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q4GdnNormParam {
    /// Number of token rows.
    pub rows: u32,
    /// Variance epsilon.
    pub eps: f32,
}

/// Parameter block for `q4_qsa_qk_store`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q4QsaStoreParam {
    /// Number of token rows.
    pub rows: u32,
    /// Non-zero for batched single-token decode mode.
    pub is_batch: u32,
    /// Variance epsilon.
    pub eps: f32,
    /// Non-zero to store keys and values into KV pages.
    pub write_kv: u32,
}

/// Parameter block for `q4_idx_q_prep` and `q4_idx_k_compress`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q4IdxPrepParam {
    /// Number of token rows.
    pub rows: u32,
    /// Non-zero for batched single-token decode mode.
    pub is_batch: u32,
    /// Variance epsilon.
    pub eps: f32,
    /// Non-zero to persist unfinished block-4 tail keys and positions.
    pub write_tail: u32,
    /// BF16 element offset of compressed `IK` inside one KV page.
    pub ik_bf_off: u32,
}

/// Parameter block for `q4_idx_score`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q4IdxScoreParam {
    /// Number of token rows.
    pub rows: u32,
    /// Score matrix stride in groups per row.
    pub max_groups: u32,
    /// Non-zero for batched single-token decode mode.
    pub is_batch: u32,
    /// BF16 element offset of compressed `IK` inside one KV page.
    pub ik_bf_off: u32,
}

/// Parameter block for `q4_idx_topk_512`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q4IdxTopkParam {
    /// Number of token rows.
    pub rows: u32,
    /// Score matrix stride in groups per row.
    pub score_stride: u32,
    /// Non-zero for batched single-token decode mode.
    pub is_batch: u32,
}

/// Parameter block for `q4_qsa_attend_part` and `q4_qsa_attend_combine`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q4AttendDecodeParam {
    /// Number of token rows.
    pub rows: u32,
    /// Number of split-K partitions.
    pub nparts: u32,
    /// Non-zero for batched single-token decode mode.
    pub is_batch: u32,
    /// Non-zero when sparse group selection indices are bound.
    pub has_sel: u32,
}

/// Parameter block for `q4_qsa_attend_prefill`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q4AttendPrefillParam {
    /// Number of token rows.
    pub rows: u32,
    /// Sequence position of row zero.
    pub start_pos: u32,
    /// Non-zero to attend over sparse selected indexer groups plus tail.
    pub use_sparse: u32,
}

/// Parameter block for `q4_route_topk` and `q4_shared_gate_dot`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q4RouteParam {
    /// Number of token rows.
    pub rows: u32,
}

/// GPU addresses of one routed expert with FP8, NVFP4 or BF16 weights.
#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
pub struct Q4ExpertAddr {
    /// Gate projection weight GPU address.
    pub w_gate: u64,
    /// Gate projection block scale address, zero for BF16.
    pub s_gate: u64,
    /// Up projection weight GPU address.
    pub w_up: u64,
    /// Up projection block scale address, zero for BF16.
    pub s_up: u64,
    /// Down projection weight GPU address.
    pub w_down: u64,
    /// Down projection block scale address, zero for BF16.
    pub s_down: u64,
    /// NVFP4 tensor factors in gate, up, down order with a final padding lane.
    pub factor: [f32; 4],
}

// Six pointers and one float4 fit 256 descriptors in one 16 KiB page.
const _: () = assert!(size_of::<Q4ExpertAddr>() == 64);

/// Geometry and output options shared by the routed matrix-vector kernels.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q4MoeMvParam {
    /// Number of token rows.
    pub rows: u32,
    /// Non-zero to add gated shared-expert output.
    pub has_shared: u32,
    /// Non-zero to inject weighted output into 4-stream residual state.
    pub has_inject: u32,
}

/// Work tile descriptor mapping one routed expert to a slice of sorted pairs.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Q4MoeTile {
    /// Routed expert index in `0..256`.
    pub expert: u32,
    /// Starting index inside the sorted pair arrays.
    pub start: u32,
    /// Number of `(row, slot)` pairs assigned to this tile (`1..=64`).
    pub count: u32,
    /// Alignment padding word.
    pub pad: u32,
}

/// Geometry shared by the routed prefill matrix kernels.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q4MoeMmParam {
    /// Total active tiles in the dispatch.
    pub ntiles: u32,
    /// Output width in elements.
    pub n: u32,
    /// Reduction width in elements.
    pub k: u32,
}

/// Parameter block for `q4_moe_combine_inject`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q4MoeCombineParam {
    /// Number of token rows.
    pub rows: u32,
    /// Hidden width per stream.
    pub dim: u32,
    /// Number of residual streams.
    pub hc: u32,
}

/// Parameter block for `q4_mtp_combine`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q4MtpCombineParam {
    /// Number of token rows.
    pub rows: u32,
    /// Hidden width per stream.
    pub dim: u32,
    /// Number of residual streams.
    pub hc: u32,
}

/// Converts raw BF16 bit pattern to `f32`.
pub const fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Unsupported group geometry or calibration must not be interpreted as NVFP4.
    #[test]
    fn modelopt_requires_matching_weight_and_activation_groups() {
        let paths: Vec<_> = (0..Q4_LAYERS)
            .map(|i| format!("model.language_model.layers.{i}.mlp.experts"))
            .collect();
        let mut config = json!({
            "quant_method":"modelopt",
            "quant_algo":"MIXED_PRECISION",
            "quantized_layers":{"model.language_model.layers.1.ple.ple_embedding.ngram_embedding":{"quant_algo":"FP8"}},
            "config_groups":{"experts":{
                "targets":paths,
                "weights":{"num_bits":4,"type":"float","group_size":16,"dynamic":false},
                "input_activations":{"num_bits":4,"type":"float","group_size":16,"dynamic":false}
            }}
        });
        for path in &paths {
            config["quantized_layers"][path] = json!({"quant_algo":"NVFP4","group_size":16});
        }
        assert_eq!(ExpertFormat::parse(Some(&config)), Ok(ExpertFormat::Nvfp4));
        for (kind, field, value) in [
            ("weights", "num_bits", json!(8)),
            ("weights", "group_size", json!(32)),
            ("input_activations", "dynamic", json!(true)),
        ] {
            let mut invalid = config.clone();
            invalid["config_groups"]["experts"][kind][field] = value;
            assert!(ExpertFormat::parse(Some(&invalid)).is_err());
        }
        config["quantized_layers"][&paths[0]]["quant_algo"] = json!("FP8");
        assert!(ExpertFormat::parse(Some(&config)).is_err());
    }
}
