# Inkling-2-Mini: speed

Measured on 2026-11-29 on an Apple M5 Max with 128 GiB of unified memory,
under macOS 27.2.1 (prior measurement; not re-measured on 2026-12-05 because
the checkpoint is not installed locally).

## Setup

- The model: Inkling-2-Mini (`thinkingmachines/Inkling-2-Mini`), a looped
  24-layer MoE checkpoint (48 logical layer visits, NVFP4 experts on layers
  0 to 19, MXFP8 experts on layers 20 to 23), with its multi-token prediction
  draft head (`mtp.safetensors`) enabled when `draft` is nonzero.
- All 3,072 routed experts stay resident in GPU memory (15.0 GiB across
  per-layer-sized slots). Total process footprint is 18.7 to 19.8 GiB.
- Command-line runs use `build/eremite` with `ctx` 16,384, `reserve` 2,
  greedy decoding (temperature 0), and a 41 KiB C source-code prompt (13,299
  tokens) generating 128 tokens.
- Model-test runs correspond to the ignored Cargo integration test
  `engine_llm::model_inkling2` (`cargo test --release --locked -p eremite-core
  --features engine --test model engine_llm::model_inkling2 -- --exact
  --ignored --nocapture --test-threads=1`) with `draft` 7, `lookup` 0, and
  greedy decoding on a 512-token prefill, 32-token plain decode, and 256-token
  adaptive MTP decode (`DraftChoice`).

## Results

### Long-prompt CLI (13,299 prompt tokens, 128 decoded)

| Mode | Prefill | Decode | Footprint |
|---|---|---|---|
| BF16 (`draft` 0, `lookup` 0) | 2,252.9 token/s (5.90 s, GPU 5.68 s) | 60.1 token/s (2.13 s, GPU 2.08 s) | 19.0 GiB |
| FP8 KV (`draft` 0, `lookup` 0, `fp8_kv`) | 2,267.7 token/s (5.86 s, GPU 5.72 s) | 60.5 token/s (2.12 s, GPU 2.07 s) | 18.7 GiB |
| BF16 + MTP (`draft` 7, `lookup` 15) | 2,297.2 token/s (5.79 s, GPU 5.63 s) | 104.0 token/s (1.23 s, GPU 1.20 s) | 19.8 GiB |

- With `draft` 7 and `lookup` 15, speculative decoding kept an average of
  2.88 of up to 15 drafts per pass (32 speculative passes, including 17
  tokens accepted from 3 context-lookup passes).

### Model test (`engine_llm::model_inkling2`, `draft` 7, `lookup` 0)

| KV cache | 512-token prefill | 32-token plain decode | 256-token MTP (`DraftChoice`) | MTP propose / verify | State at 4,096 tokens |
|---|---|---|---|---|---|
| BF16 (default) | 2,348.9 token/s (0.218 s) | 64.7 token/s (0.494 s) | 91.2 token/s (2.807 s, 1.30 kept/pass) | 3.6 ms / 28.2 ms | 338.08 MiB (snapshot 194.06 MiB) |
| FP8 E4M3 (`fp8_kv`) | 2,336.7 token/s (0.219 s) | 63.6 token/s (0.503 s) | 95.4 token/s (2.682 s, 1.48 kept/pass) | 3.7 ms / 28.9 ms | 183.38 MiB (snapshot 110.08 MiB) |

- Vision encoding (160 x 160 PNG, 16 visual tokens) ran in 0.189 s (BF16) and
  0.193 s (FP8 KV).

### Micro-benchmark (`build/eremite --bench --draft 7 --reserve 2`, `pos=512`)

- Full forward pass: `m=1` 15.28 ms (65.4 token/s), `m=8` 28.51 ms (1.87x of
  `m=1`), `m=512` 217.98 ms (2,348.8 token/s), `m=1024` 393.32 ms (2,603.5
  token/s, sync gap 1.05 ms).
- MTP draft proposal (`draft` 7): 4.02 ms wall (3.79 ms GPU).

## FP8 KV cache (`fp8_kv`)

- `fp8_kv` is approximate: global, sliding-window, and draft-head KV rows use
  1,040 bytes per token (1,024 FP8 E4M3 codes and 8 FP16 per-head scales)
  instead of 2,048 bytes in BF16 (50.8% of BF16 KV bytes). Short-convolution
  and draft-head feature rings remain in FP32.
- During prefill, `fp8_kv` uses a reusable BF16 dequantization slab so
  FlashAttention runs at full threadgroup occupancy while reading half the KV
  cache bytes from memory.
- Perplexity on the same C source prompt (`--perplexity --prefill 10500`, 2,799
  scored tokens, `draft` 0, `lookup` off): BF16 `1.4925` (2,524/2,799 top-1,
  59.64 token/s) vs `fp8_kv` `1.4929` (2,520/2,799 top-1, 59.75 token/s).

## Limits

- Single-request throughput is reported above. Concurrent batched decoding
  scales up to 8 requests per call (`m=8` takes 1.87x of `m=1` at `pos=512`).
- Greedy decoding only. Non-zero temperature changes draft acceptance rates.
