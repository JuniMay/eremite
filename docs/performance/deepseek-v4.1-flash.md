# DeepSeek V4.1 Flash: speed

Measured on 2026-12-05 on an Apple M5 Max with 128 GiB of unified memory,
under macOS 27.2.1.

## Setup

- The model: DeepSeek V4.1 Flash (`deepseek-ai/DeepSeek-V4.1-Flash-1017`),
  measured with Unsloth's UD-IQ1_M GGUF routed experts and with the
  checkpoint's native MXFP4 routed experts.
- Settings: `ctx` 16,384, `lookup` 15, `memory` 64 GiB (plus matched 52 GiB
  decode and multi-request runs), `reserve` 2 GiB for CLI (`4` GiB in
  multi-request tests), greedy decoding (temperature 0), thinking off,
  dependency-pruned prefills on (default).
- About 58 to 62 GiB of RAM was free before each run. At the 64 GiB cap, the
  expert cache held up to 6,331 UD-IQ1_M slots (54.4 GiB) during plain decode,
  5,476 UD-IQ1_M slots (53.8 GiB) during speculative decode, 5,026 UD-IQ1_M
  slots (47.3 GiB) during prefill, or 2,764 MXFP4 slots (48.6 GiB) during
  prefill.
- Prefill runs read a 41 KiB C source file (11,216 prompt tokens, `--raw -n 1`,
  cold expert cache).
- Decoding runs used `build/eremite` on a 29-token C implementation prompt
  generating 256 tokens from a cold expert cache, both without drafting
  (`draft` 0) and with DSpark speculative drafting (`draft` 3).
- Multi-request runs used the ignored Cargo unit test
  `model::deepseek::checkpoint_tests::model_deepseek_passes` in `eremite-core`
  (`--features engine -- --exact --ignored --nocapture --test-threads=1`) with
  `EREMITE_PASSES_NO_GARBAGE=1` and `EREMITE_PASSES_PHASES=1` on the same
  41 KiB C source input at 40 GiB (`1024 / 16 / 4`, 4,141 slot ceiling),
  52 GiB (`64 / 64 / 1` and `128 / 32 / 4`, 5,383 slot ceiling), and 64 GiB
  (`64 / 64 / 1` at 5,844 ceiling; `128 / 32 / 4` at 5,991 ceiling).

## Results

### Single-request CLI (`build/eremite`, 64 GiB cap)

| Experts | Prefill (11,216 tokens) | Decode (256 tokens, `draft` 0) | Decode (256 tokens, `draft` 3) |
|---|---|---|---|
| UD-IQ1_M | 819.2 token/s (13.69 s, GPU 9.24 s, 122.62 GB read) | 25.4 token/s (10.06 s, GPU 6.93 s, 95.4% hits) | 31.7 token/s (8.07 s, GPU 5.55 s, 93.5% hits) |
| MXFP4 | 531.8 token/s (21.09 s, GPU 9.20 s, 267.89 GB read) | — | — |

- At a tighter 52 GiB cap (`5,383` ceiling for `draft` 0, `4,684` for
  `draft` 3), UD-IQ1_M decoded 256 tokens at 24.6 token/s (10.40 s, GPU
  6.92 s, 94.6% hits, 5,261 slots, 6,842 evictions) with `draft` 0, and
  27.1 token/s (9.44 s, GPU 5.79 s, 92.5% hits, 4,406 slots, adaptive drafter
  selecting 1 draft 99 times) with `draft` 3.
- Dependency-pruned prefill computes 29,552 decoder row-layers on the
  11,216-token prompt (pruning per layer across layers 21 to 39) while keeping
  every output byte identical to unpruned prefill.
- Per-token host overhead on 64 GiB UD-IQ1_M decode was `1.0 ms` prefetch and
  `0.1 ms` adapt (`draft` 0; GPU idle `11.7 ms`), and `0.9 ms` prefetch and
  `0.1 ms` adapt (`draft` 3; GPU idle `9.3 ms`).
- With `draft` 3 on UD-IQ1_M, DSpark chooses the draft count dynamically from
  measured pass speed. At 64 GiB, runs settled between 27.0 token/s (9.50 s,
  GPU 7.26 s, 30 passes at 3 drafts after sustained load) and 31.7 token/s
  (8.07 s, GPU 5.55 s, 80 passes at 2 drafts, 1.62 drafts kept per pass).

### Kernel micro-benchmark (`build/eremite --bench --memory 64 --reserve 2`, UD-IQ1_M)

- Multi-row batch scaling (`2, 4, 8` rows vs 1 row): `wo_a` (grouped FP8)
  `1.05x, 1.56x, 4.40x`; `wq_b` (FP8) `1.01x, 1.49x, 2.84x`; `gate` (BF16)
  `1.15x, 1.25x, 2.25x`.
- Single-row decode kernels: `wq_a` 14.9 us (440.9 GB/s); `wq_b` 76.9 us
  (545.4 GB/s); `wkv` 7.0 us (373.0 GB/s); `wo_b` 78.9 us (531.5 GB/s); `head`
  (`q6_k`, 129,280 x 5,120) 1,171.5 us (463.5 GB/s); 6 routed UD-IQ1_M experts
  159.8 us (270.0 GB/s); signal round trip 135.9 us.
- Prefill GEMM (1,024 rows): `wq_a` 307.3 us (43.7 TFLOPS), `wq_b` 1,909.2 us
  (45.0 TFLOPS), `wkv` 240.0 us (22.4 TFLOPS), `wo_a` 2,324.4 us
  (29.6 TFLOPS), `wo_b` 3,289.4 us (26.1 TFLOPS). Later GEMMs in this run
  reflected thermal clock reduction after sustained back-to-back runs.
- Clock-idle check (`6 x wq_a`): 102.7 us after 0 ms idle, 143.9 us after 3 ms
  idle, and 119.0 us after 3 ms kept busy.

### Multi-request passes (`model_deepseek_passes`, UD-IQ1_M)

| Cap | Prompt / decode / rows | Slot ceiling | Sequential (GPU busy) | Interleaved (GPU busy) | Worst slowdown | Evictions |
|---|---|---|---|---|---|---|
| 40 GiB | 1,024 / 16 / 4 | 4,141 | 44.77 s (12.92 s) | 46.07 s (13.11 s) | 1.77x (pass 0: 25.13 to 44.46 s) | 70,955 |
| 52 GiB | 64 / 64 / 1 | 5,383 | 6.69 s (4.13 s) | 6.03 s (4.10 s) | 1.80x (pass 1: 2.88 to 5.20 s) | 5,145 |
| 64 GiB | 64 / 64 / 1 | 5,844 | 6.43 s (4.11 s) | 5.51 s (4.03 s) | 1.68x (pass 1: 2.80 to 4.71 s) | 4,390 |
| 52 GiB | 128 / 32 / 4 | 5,383 | 15.44 s (6.59 s) | 15.35 s (6.47 s) | 1.52x (pass 1: 6.33 to 9.60 s) | 25,033 |
| 64 GiB | 128 / 32 / 4 | 5,991 | 13.20 s (6.21 s) | 12.53 s (6.07 s) | 1.51x (pass 1: 5.30 to 7.99 s) | 19,165 |

- Every interleaved run checked bit-for-bit logit equality against running each
  pass alone (second pass prompt lengths are two-thirds of the first pass: 683,
  43, and 86 tokens per row).
- Single-step batch decoding supports up to 8 sequences per call (`BATCH_ROWS
  = 8`) with bit-exact equality against single-sequence decoding.

## Limits

- Decoding and multi-request speeds depend strongly on available RAM and the
  resulting expert cache hit rate. Runs with more free memory retain more
  routed experts and run faster.
- Sustained back-to-back runs reduce GPU clock speeds thermally, widening GPU
  busy times between cool and warm runs.
- Greedy decoding only. Non-zero temperature changes speculative draft
  acceptance rates.
