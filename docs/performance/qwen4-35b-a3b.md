# Qwen4-35B-A3B: speed

Measured on 2026-12-06 on an Apple M5 Max with 128 GiB of unified memory
(about 57 to 59 GiB free before each run), under macOS 27.2.1.

## Setup

- The model: Qwen4-35B-A3B (`Qwen/Qwen4-35B-A3B-FP8`, 60.2 GB on disk), a
  40-layer hybrid checkpoint with 30 Gated DeltaNet layers, 10 Query-Sparse
  Attention (QSA) layers (sparse block-4 top-512 group indexer active above
  2,048 tokens, selecting up to 2,048 KV tokens plus up to 3 tail tokens),
  256 routed FP8 experts per layer (10,240 experts total, top-8 active plus
  1 shared expert), 128 per-layer embedding (PLE) shards (19.08 GiB total),
  a lazy BF16 vision tower, and a built-in 1-layer multi-token prediction
  (MTP) draft head loaded when `draft` is nonzero.
- Loading starts in on-demand streaming mode for routed experts (`ExpertStore`
  faults experts into GPU memory as tokens select them) and streams layer-1
  PLE rows (2 KiB/token) directly from SSD without eager preload on load.
  When all 10,240 experts become resident and mapped without eviction, decode
  promotes automatically to the zero-sync all-resident fast path and falls back
  to streaming immediately if any slot is evicted or unmapped.
- The 2026-12-06 all-resident rows below were measured with `memory` 72 GiB and
  `reserve` 2 GiB with all 10,240 routed experts (30.6 GiB) and all 128 PLE
  shards (19.08 GiB) resident in memory (total process footprint 55.4 to
  57.1 GiB).
- The 2026-12-06 streaming rows cap `memory` at 32 GiB or 24 GiB (`reserve`
  2 GiB) from a cold cache, keeping 0 of 128 PLE shards cached and streaming
  uncached experts and PLE rows on demand from SSD.
- Command-line runs use `build/eremite` with greedy decoding (`-t 0`),
  `--think 0` (unless `--raw`), one model process at a time, and thermal
  cooldown intervals (30 s after short runs, 45 s after long-context runs).
- Short-context runs use a 33-token chat-templated Rust binary search tree
  prompt generating 256 tokens.
- Long-context runs use `core/src/engine/kv_pages.rs` (44,128 bytes of Rust
  source code; 12,009 tokens with the chat template, 11,999 tokens with
  `--raw`) with `--ctx 16384`, generating 256 tokens across the active QSA
  sparse indexer.

## Results

### Long-context CLI (12,009 prompt tokens, 256 decoded, all-resident)

| Mode | Prefill | Decode | Drafts kept / pass | Footprint |
|---|---|---|---|---|
| Plain (`draft` 0, `lookup` off) | 1,354.6 token/s (8.87 s) | 66.4 token/s (3.85 s) | — | 55.8 GiB |
| FP8 KV (`draft` 0, `lookup` off, `fp8_kv`) | 1,331.3 token/s (9.02 s) | 65.6 token/s (3.90 s) | — | 55.7 GiB |
| Lookup (`draft` 0, `lookup` 15) | 1,358.2 token/s (8.84 s) | 65.9 token/s (3.88 s) | 1.00 (1 pass, 1/15) | 56.0 GiB |
| MTP (`draft` 5, `lookup` off) | 1,350.7 token/s (8.89 s) | 85.8 token/s (2.98 s) | 0.86 (132 passes) | 56.9 GiB |
| FP8 KV + MTP (`draft` 5, `lookup` off, `fp8_kv`) | 1,314.1 token/s (9.14 s) | 72.7 token/s (3.52 s) | 0.69 (140 passes) | 56.8 GiB |
| MTP + lookup (`draft` 5, `lookup` 15) | 1,345.3 token/s (8.93 s) | 86.3 token/s (2.97 s) | 0.95 (126 passes) | 57.1 GiB |

- Standalone raw prefill of `core/src/engine/kv_pages.rs` (11,999 tokens,
  `draft` 0, `lookup` off) ran in 8.81 s (1,362.3 token/s, 55.8 GiB footprint).
- All four chat-templated long-context modes produced byte-identical 256-token
  greedy output.
- Sustained plain decode slows by only 2.7% from 33 tokens (68.2 token/s) to
  12,009 tokens (66.4 token/s), with 0.4 GiB of additional process footprint
  for the 12,009-token KV cache.
- Every run recorded 0 system swapouts, 0 compressed pages, and 0 expert
  evictions.

### Short-context CLI (33 prompt tokens, 256 decoded)

| Budget / Mode | Prefill | Decode | Expert hit rate | Cache slots | Footprint |
|---|---|---|---|---|---|
| 72 GiB resident (`draft` 0, `lookup` off) | 83.0 token/s (0.40 s) | 68.2 token/s (3.75 s) | 100.0% | 10,240 (30.6 GiB) | 55.4 GiB |
| 72 GiB resident (`draft` 0, `lookup` 15) | 95.9 token/s (0.34 s) | 68.6 token/s (3.73 s) | 100.0% | 10,240 (30.6 GiB) | 55.4 GiB |
| 72 GiB resident (`draft` 3, `lookup` off) | 91.4 token/s (0.36 s) | 92.6 token/s (2.76 s) | 100.0% | 10,240 (30.6 GiB) | 56.3 GiB |
| 72 GiB resident (`draft` 5, `lookup` off) | 86.1 token/s (0.38 s) | 92.2 token/s (2.78 s) | 100.0% | 10,240 (30.6 GiB) | 56.3 GiB |
| 32 GiB streaming (`draft` 0, `lookup` off) | 30.8 token/s (1.07 s) | 38.1 token/s (6.72 s) | 99.1% | 8,927 (26.7 GiB) | 31.0 GiB |
| 24 GiB streaming (`draft` 0, `lookup` off) | 30.7 token/s (1.07 s) | 37.8 token/s (6.78 s) | 98.9% | 6,252 (18.7 GiB) | 24.3 GiB |

- On `draft` 3, adaptive draft choice ran 122 speculative passes and kept
  1.02 drafts per pass (`+35.7%` over `draft` 0). On `draft` 5, it ran 125
  passes and kept 0.97 drafts per pass (`+35.2%`).
- Under the 32 GiB and 24 GiB caps, the decode phase read 13.93 GB (0.97 s)
  and 22.25 GB (1.11 s) from SSD, respectively, with 1,059 and 7,137 expert
  evictions and 0 system swapouts.
- All six short-context runs produced byte-identical 256-token greedy output.

## FP8 KV cache (`fp8_kv`)

- `fp8_kv` is approximate: each 256-token QSA or MTP KV page stores 128 KiB of
  256-byte-aligned FP8 E4M3 `K` codes, 128 KiB of FP8 E4M3 `V` codes, 16 KiB of
  BF16 block-4 compressed indexer keys (`IK`), and 2 KiB of paired FP16
  `(K, V)` per-head scales (274 KiB raw, 51.9% of BF16's 528 KiB on disk;
  288 KiB GPU-page-rounded, 54.5% of BF16 GPU KV memory). Keeping `IK` in BF16
  preserves exact sparse top-512 group selection.
- Fixed rolling recurrent state (Gated DeltaNet convolution and matrix state,
  PLE convolution history, and unfinished indexer tails, about 40 MiB) stays in
  FP32 and BF16.
- At 4,096 tokens with MTP enabled, KV page growth drops from 95,158,272 B
  (BF16) to 52,084,736 B (FP8 KV). At 128k tokens, KV page GPU memory drops
  from 2.64 GiB to 1.44 GiB (2.90 GiB to 1.58 GiB with MTP).
- Perplexity on `core/src/engine/kv_pages.rs` (`--perplexity --prefill 10500`,
  1,499 scored tokens, `draft` 0, `lookup` off): BF16 `1.4268` (1,341/1,499
  top-1) vs `fp8_kv` `1.4248` (1,338/1,499 top-1).
- In back-to-back cool 12,009-token runs on the same machine (`draft` 0,
  `lookup` off), `fp8_kv` prefilled in 9.02 s (1,331.3 token/s) and decoded at
  65.6 token/s vs BF16's 10.62 s (1,130.7 token/s) and 65.8 token/s.
- `--check-batch --draft 5 --fp8-kv` on `core/src/engine/kv_pages.rs` (12,009
  tokens): 0 of 248,320 paired logits differ, and 0 of 248,320 first-row verify
  logits differ against single-token decode.
- Checkpoint integration test (`qwen4::qwen4_checkpoint_fp8_kv_suite`):
  state-copy plus snapshot-restore matches mid-prompt capture with 0.000000
  maximum absolute logit difference, verify row 0 matches single-row decode
  with 0.000000 maximum difference, and native MTP greedy output matches plain
  FP8 KV decode identically.

## Parity and verification checks

- `--check-batch --draft 5` on `core/src/engine/kv_pages.rs` (12,009 tokens):
  0 of 248,320 paired logits differ, and 0 of 248,320 first-row verify logits
  differ against single-token decode.
- Checkpoint integration suite (`qwen4::`): state-copy plus snapshot-restore
  matches mid-prompt capture with 0.000000 maximum absolute logit difference,
  and verify row 0 matches single-row decode with 0.000000 maximum difference.
- Multimodal image check: lazy vision weight load plus encoding of a
  10 x 30 patch image (75 visual tokens) completes in 0.50 s, and a synthetic
  256 x 256 solid-red PNG (64 visual tokens) decodes cleanly as `" red"`.

## Limits

- Single-request throughput is reported above. Concurrent batched decoding
  accepts up to 8 rows per call.
- Greedy decoding (`-t 0`) only. Non-zero temperature changes MTP draft
  acceptance rates.
- The 1-layer MTP drafter runs the full 248,320-token LM head and waits for
  each proposed token on the host before proposing the next step, so adaptive
  draft choice favors 1 to 2 proposals per pass (`84` to `110` of `122` to
  `132` passes).
- Per-run `GPU` time prints `0.00 s` during all-resident decode because
  completed-buffer timing drains on `gpu_check_finished` rather than
  `gpu_wait_until_finished`.
