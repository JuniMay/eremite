# MiniMax-H3 image and video performance

On an Apple M5 Max with a 40-core GPU and 128 GiB of unified memory,
a 1344 × 768 clip with 124 frames took **379.53 s** on average, down
from 538.22 s (−29.5%). A 2048 × 2048 image took **16.39 s**, down
from 18.84 s (−13.0%). These times exclude loading.

The two comparisons below cover successive rounds of optimization.
Each uses its own baseline and launch order. Compare the paired times
within each round.

## Measurement method

Both paths used release builds, the same INT8 ConvRot checkpoints,
the NVFP4 Qwen3-VL encoder, fixed inputs and seed 42. Images used six
denoising steps. Videos used a four-step low-rank adapter (LoRA) at
strength 1, 24 frames per second and 32 kHz stereo audio. FL2VA generated
video from text alone or with a first frame. REF2VA used a synthetic
image, clip and soundtrack as references.

Times below are sums of measured stages in seconds. They include prompt
encoding, conditioning where applicable, denoising, visual and audio
decoding, and final PNG or MP4 encoding. Loading, test input preparation,
checksum calculations, output verification and server overhead are outside
those totals. Percentages use unrounded times. Negative changes mean less
time. Each pair compares the same input on both paths.

The smaller image tests set the internal canvas directly. The
[image model](../../core/src/model/minimax_h3/image_model.rs) defaults to
a minimum generation area of 4,194,304 pixels. A smaller requested output
can still use a 2048 × 2048 canvas.

## Paired generation times

The reference includes the first round of changes. It processes 32 queries
per attention tile, transposes INT8 matrix products, packs adapter and base
inputs together and queues one video decoder block ahead. The second round
writes scores directly to shared memory, uses smaller products for short
final tiles and combines projections with residual additions. The worst
pair is the largest percentage change in each row.

| Input | Canvas | Pairs | Reference (s) | Optimized (s) | Mean change | Worst pair |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Image | 512 × 512 | 4 | 1.40 | 1.14 | −18.5% | −16.5% |
| Image | 1024 × 1024 | 4 | 3.97 | 3.60 | −9.2% | −7.6% |
| Image | 2048 × 2048 | 8 | 18.84 | 16.39 | −13.0% | −10.6% |
| Text to video | 512 × 288, 22 frames | 4 | 4.48 | 4.07 | −9.2% | −7.9% |
| First frame | 512 × 288, 22 frames | 4 | 5.77 | 5.35 | −7.3% | −5.7% |
| References | 512 × 288, 22 frames | 4 | 6.07 | 5.59 | −7.8% | −6.1% |
| References | 768 × 448, 39 frames | 4 | 18.53 | 16.44 | −11.3% | −9.6% |
| Text to video | 1344 × 768, 124 frames | 2 | 538.22 | 379.53 | −29.5% | −28.5% |

The full-size video used the FL2VA text input and 37,733 denoiser positions.
The four launches ran in reference, optimized, optimized, reference order.
The stage table omits about 1 ms of input preparation per text-only clip.
The totals include that time.

| Full-size video stage | Reference (s) | Optimized (s) | Mean change | Worst pair |
| --- | ---: | ---: | ---: | ---: |
| Prompt encoding | 0.40 | 0.31 | −21.9% | −20.7% |
| Denoising | 499.05 | 346.72 | −30.5% | −29.6% |
| Video decoding | 38.01 | 32.02 | −15.8% | −13.9% |
| Audio decoding | 0.50 | 0.21 | −56.9% | −56.4% |
| MP4 encoding | 0.26 | 0.27 | +1.7% | +1.9% |

All 34 paired requests finished faster. The smallest reduction was 5.7%.
Each workload ran in both launch orders. Each full-size clip used a fresh
process. Other launches ran the input sequence twice, comparing requests
at the same position. The 2048 × 2048 set repeated both orders.

For 2048 × 2048, mean prompt time fell from 247 to 193 ms, denoising from
17.20 to 15.04 s and image decoding from 1.25 to 1.01 s. The first request
after loading fell from 18.99 to 16.51 s. The second fell from 18.69 to
16.27 s. A separate comparison alternated both implementations on the
same loaded weights. Its four pairs averaged 19.32 and 16.81 s, with
reductions of 4.8–19.3%. Absolute times varied across processes.

Prompt encoding improved on average for every input. The largest individual
prompt slowdown in the separate-process pairs was 7.05% on a short
text-to-video request. Preparing the first frame after prompt encoding
took 480 ms on average versus 460 ms for the reference. An isolated
comparison alternated the two convolution kernels on identical resident
weights and a 512 × 288 input. After warming each kernel once, eight
pairs averaged 359.6 and 359.0 ms. The difference did not recur in the
isolated check. For 124-frame clips, MP4 encoding rose from 264 to 269 ms.

Loading the model for 2048 × 2048 images averaged 5.87 s on the reference
and 5.84 s on the optimized build. Video loading ranged
from 6.39 to 6.53 s across workload means. The full-size measurements
use the four-step adapter. The default 20-step run remains unmeasured.

The memory controller ran with a 52 GiB limit and a 4 GiB reserve.
Peak accounted memory changed from 34.86 to 34.64 GiB for the 2048 × 2048
image and from 48.11 to 46.09 GiB for the full-size video. These are engine
measurements. Process memory and total system memory can differ.

## Estimated matrix time

For a rough compute limit, assume 132.7 trillion INT8 operations per
second and 66.4 trillion FP16 or BF16 operations per second. Count a
multiply-add twice. At those rates, the main denoiser and visual decoder
matrix products would take about 9.8 s for the 2048 × 2048 image and
187 s for the 124-frame clip. These estimates use the measured sequence
lengths, matrix padding, decoder tiles and step counts.

The estimate assumes peak throughput throughout. It omits data movement,
softmax, other elementwise work, synchronization, prompt processing, audio
and file encoding. Sustained GPU clocks and bandwidth were not measured.

## Implementation

- The [MiniMax attention kernel](../../core/kernels/minimax_h3_quant.metal)
  writes unscaled scores directly into threadgroup memory. Each pair of GPU
  lanes scales and normalizes one query. The last incomplete group of keys
  receives a mask. The key order, 64-key reduction and FP32 accumulation
  stay the same. INT8 and FP16 projections use 16-row products when at most
  16 rows remain. Full INT8 tiles check bounds once.
- The [text encoder](../../core/src/model/minimax_h3/text_encoder.rs)
  uses a 64 × 32 product for up to 128 rows. At 129–256 rows, it uses the
  smaller tile only for projections from the hidden stream. Larger batches
  use the original 128 × 64 product. Both products accumulate in FP32,
  traversing 64 input channels at a time.
- The [vision encoder](../../core/src/model/minimax_h3/vision_encoder.rs)
  and text encoder share attention with the denoiser and decoders. Vision
  uses 72 channels for scaling and output even though storage has 128.
  Text uses the original grouped keys and values and masks future tokens.
- The [denoiser](../../core/src/model/minimax_h3/dit.rs) reuses one buffer
  for the query, key and value projection, the attention result and the
  feed-forward projection. Only the text refiner stores an intermediate
  gated activation. With a low-rank adapter, the denoiser prepares the
  unrotated BF16 adapter input and the rotated INT8 input together.
  It adds the adapter contribution before applying the residual gate.
- The [image decoder](../../core/src/model/minimax_h3/image_vae.rs) writes
  the normalized and gated results straight into padded FP16 inputs after
  computing them in FP32. The [video decoder](../../core/src/model/minimax_h3/video_vae.rs)
  adds scaled INT8 projection results directly to the residual stream.
  It queues one block ahead when running alone and drains pending work
  on cancellation, before sharing the queue and before leaving the tile.
- [Audio convolutions](../../core/kernels/minimax_h3_audio_vae.metal)
  check output channel bounds once for complete groups. The upsampler
  computes the valid input range once per output position. Both keep the
  order of the floating-point multiply-adds.

## Earlier measurements

These measurements compare the initial implementation with the first
round of optimizations, which became the reference in the tables above.

### Images

The loaded-model test alternated implementations within one process.
For 2048 × 2048, it ran original, revised, revised, original and repeated
in the opposite order in a second process. The two orders reduced the
mean by 18.3% and 14.9%. The smaller cases used one four-request sequence
per size. Their first prompt includes encoder warm-up.

| Canvas | Pairs | Original (s) | Revised (s) | Mean change | Worst pair |
| --- | ---: | ---: | ---: | ---: | ---: |
| 512 × 512 | 2 | 1.71 | 1.59 | −6.9% | −2.4% |
| 1024 × 1024 | 2 | 5.10 | 4.61 | −9.5% | −8.1% |
| 2048 × 2048 | 4 | 22.63 | 18.90 | −16.5% | −8.6% |

At 2048 × 2048, denoising fell from 20.91 to 17.31 seconds and image
decoding from 1.38 to 1.26 seconds.

#### First image in a new process

At 2048 × 2048, three pairs improved and one regressed. Across **all four**
pairs, the mean rose from 23.58 to 26.05 seconds (+10.5%). Loading separately
averaged 5.90 and 5.92 seconds. There is no reliable first-image speedup in
these samples.

| Launch order | Original (s) | Revised (s) | Change |
| --- | ---: | ---: | ---: |
| Original first | 19.82 | 35.72 | +80.2% |
| Revised first | 31.56 | 31.38 | −0.6% |
| Revised first, repeat | 20.77 | 18.82 | −9.4% |
| Original first, repeat | 22.16 | 18.27 | −17.6% |

The first two pairs used a 40-second interval between processes and the
repeats used 10 seconds. The largest slowdown affected denoising and
decoding together. The cause was not established. To check sensitivity to
launch conditions, a separate run interleaved whole denoising steps and
decoder tiles on the same loaded weights, reversing assignment in a second
run. Denoising blocks per step took 17.9% less time and decoder tiles took
4.6% less. These component measurements exclude the rest of the request.

### Video

Each row covers two pairs with the launch order reversed. The FL2VA
checkpoint generated a text-only clip and then a clip conditioned on a
first frame. The REF2VA checkpoint generated one reference-conditioned
clip per process. The 39-frame case spans two temporal decoder chunks.

| Input | Resolution and frames | Original (s) | Revised (s) | Mean change | Worst pair |
| --- | --- | ---: | ---: | ---: | ---: |
| Text | 512 × 288, 22 | 4.47 | 3.94 | −11.8% | −11.7% |
| First frame | 512 × 288, 22 | 5.79 | 5.26 | −9.2% | −8.4% |
| References | 512 × 288, 22 | 9.91 | 7.01 | −29.3% | −16.6% |
| References | 768 × 448, 39 | 22.12 | 19.77 | −10.6% | −8.2% |

The short reference pairs differed substantially (−41.7% and −16.6%).
The larger reference case reduced denoising from 16.76 to 14.90 seconds
and visual decoding from 3.38 to 2.86 seconds. Its prompt encoding rose
from 0.765 to 0.793 seconds. The largest paired prompt increase was 5.8%.
Video model loading averaged about 6.5–6.7 seconds across these cases.
The first comparison covered clips up to 39 frames.

## Verification

The compared runs matched SHA-256 checksums of prompt representations,
denoised latents, raw RGB and, for video, audio latents and stereo samples
before encoding. Tests decoded the PNG and MP4 outputs in memory. PNG
pixels had to match exactly. MP4 checks cover decoded video and audio
properties because encoder metadata can vary.

### Reproducibility when sharing the GPU

A request can run an entire transformer block at once or yield between
slices when another request needs the GPU. Both schedules now choose the
same normalization kernel for a given adapter configuration. Without an
adapter, the kernel combines normalization, rotation and INT8 quantization.
Each slice advances the input, modulation indices and output together.
The temporary quantized rows start at zero in every slice.

Previously, slicing without an adapter changed the order of FP32 additions
in the sum of squares. This could change rounding, then INT8 values and
finally pixels and audio, even with the same seed. For these requests the
reference is the original output when running alone. Earlier time-sliced
results can differ.

After the correction, both schedules produced identical latents in the
image, FL2VA and REF2VA checkpoint tests. End-to-end checks also matched
the original solo output for the 512 × 512 image after cancellation and
for 512 × 288 FL2VA video from text or a first frame. The FL2VA and REF2VA
four-step adapter checks matched their respective controls under both
schedules. The video comparison covered raw pixels and stereo samples.

The [checkpoint tests](../../core/tests/model/minimax_h3.rs) compare the
raw output arrays bit for bit with a synthetic prompt. They need only
the denoiser weights. Set `EREMITE_MINIMAX_H3_IMAGE_DIT` to the image
checkpoint for the first command. For the second, set
`EREMITE_MINIMAX_H3_VIDEO_DIT` to either the FL2VA or REF2VA checkpoint.
Run it once per variant. An unset variable skips that check.

```sh
cargo test --release --locked -p eremite-core --features engine --test model \
  minimax_h3::model_minimax_h3_image_schedule -- --exact --ignored --nocapture --test-threads=1
cargo test --release --locked -p eremite-core --features engine --test model \
  minimax_h3::model_minimax_h3_video_schedule -- --exact --ignored --nocapture --test-threads=1
```

### Kernel and cancellation checks

The interruption checks included cancellation during a time-sliced
denoising pass, cancellation at the first preview and a subsequent
request on the same model.

Run `make gpu-test` to exercise the Metal fixtures. They cover sliced and
full attention, both INT8 bias modes and the separate padding limits for
BF16 and INT8. Set `EREMITE_MINIMAX_H3_VIDEO_VAE` to the video decoder
checkpoint. This test cancels at a decoder block boundary, checks that
the queue drained and compares a subsequent decode on a shared GPU
byte for byte with the original frame.

```sh
cargo test --release --locked -p eremite-core --features engine --test model \
  minimax_h3::model_minimax_h3_video_vae -- --exact --ignored --nocapture --test-threads=1
```

The timing runs used instrumented builds with matched seeds, stage timers
and in-memory checksums. The timings precede the GPU dispatch cleanup and
the scheduling correction. The correctness checks run separately.
