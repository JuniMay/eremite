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
- About 81 to 84 GiB of RAM was free before each 64 GiB run (after purging the
  system file cache), so every 64 GiB run reached its full slot ceiling: 6,626
  UD-IQ1_M slots (5,927 with `draft` 3 stage experts resident) and 3,640 MXFP4
  slots (3,256 with `draft` 3). Active cache sizes inside the 64 GiB shared
  model budget reached 6,571 UD-IQ1_M slots (56.7 GiB) during `draft` 0 decode,
  5,735 UD-IQ1_M slots (56.0 GiB) during `draft` 3 decode, 5,230 UD-IQ1_M slots
  (49.3 GiB) during prefill, 3,184 MXFP4 slots (56.0 GiB) during `draft` 0
  decode, 2,761 MXFP4 slots (55.3 GiB) during `draft` 3 decode, and 2,764 MXFP4
  slots (48.6 GiB) during prefill.
- Heavy GPU runs were separated by cooldown pauses of 45 to 75 seconds so GPU
  clocks remained unthrottled.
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
  (`64 / 64 / 1` and `128 / 32 / 4`, 6,626 slot ceiling).

## Results

### Single-request CLI (`build/eremite`, 64 GiB cap)

| Experts | Prefill (11,216 tokens) | Decode (256 tokens, `draft` 0) | Decode (256 tokens, `draft` 3) |
|---|---|---|---|
| UD-IQ1_M | 828.5 token/s (13.54 s, GPU 8.95 s, 122.60 GB read) | 25.7 token/s (9.98 s, GPU 6.97 s, 95.5% hits, 55.12 GB read) | 33.5 token/s (7.63 s, GPU 5.11 s, 93.9% hits, 63.62 GB read) |
| MXFP4 | 526.8 token/s (21.29 s, GPU 8.74 s, 267.78 GB read) | 12.3 token/s (20.78 s, GPU 8.77 s, 90.9% hits, 218.77 GB read) | 12.0 token/s (21.36 s, GPU 7.48 s, 87.1% hits, 249.19 GB read) |

- At a tighter 52 GiB cap (`5,383` ceiling for `draft` 0, `4,684` for
  `draft` 3), UD-IQ1_M decoded 256 tokens at 24.6 token/s (10.40 s, GPU
  6.92 s, 94.6% hits, 5,261 slots, 6,842 evictions) with `draft` 0, and
  27.1 token/s (9.44 s, GPU 5.79 s, 92.5% hits, 4,406 slots, adaptive drafter
  selecting 1 draft 99 times) with `draft` 3.
- On MXFP4 at 64 GiB, decoding is SSD-read-limited (`48.8 ms/token` read wait
  with `draft` 0; `58.1 ms/token` with `draft` 3). Keeping the 6.8 GiB stage
  experts resident for `draft` 3 reduces the routed cache from 3,184 to 2,761
  slots (`90.9%` to `87.1%` hit rate, 14,324 to 17,698 evictions) and raises
  SSD reads from 218.77 to 249.19 GB, offsetting the GPU savings (`8.77 s` to
  `7.48 s`).
- Dependency-pruned prefill computes 29,552 decoder row-layers on the
  11,216-token prompt (pruning per layer across layers 21 to 39) while keeping
  every output byte identical to unpruned prefill.
- Per-token host overhead at 64 GiB was `0.9 ms` prefetch and `0.1 ms` adapt
  for UD-IQ1_M (`draft` 0 GPU idle `11.3 ms`; `draft` 3 GPU idle `9.3 ms`),
  and `1.0 ms` / `0.8 ms` prefetch and `0.1 ms` adapt for MXFP4 (`draft` 0 GPU
  idle `46.4 ms`; `draft` 3 GPU idle `53.6 ms`).
- With `draft` 3, DSpark chooses the draft count dynamically from measured pass
  speed: on 64 GiB UD-IQ1_M the run above kept 1.62 drafts per pass across 96
  speculative passes (`0x4, 1x8, 2x80, 3x8`); on 64 GiB MXFP4 it kept 1.43
  drafts per pass across 103 speculative passes (`0x6, 1x46, 2x50, 3x7`). Early
  cold-cache read timing can also steer the selector toward `draft` 1 or 3.

### Kernel micro-benchmark (`build/eremite --bench --memory 64 --reserve 2`)

- **UD-IQ1_M (`6,626` ceiling, cool GPU):**
  - Multi-row batch scaling (`2, 4, 8` rows vs 1 row): `wo_a` (grouped FP8)
    `1.02x, 1.23x, 3.09x`; `wq_b` (FP8) `1.02x, 1.20x, 2.06x`; `gate` (BF16)
    `1.07x, 1.22x, 1.68x`.
  - Single-row decode kernels: `wq_a` 14.9 us (441.0 GB/s); `wq_b` 76.2 us
    (550.7 GB/s); `wkv` 7.1 us (370.0 GB/s); `wo_a` 60.9 us (550.8 GB/s);
    `wo_b` 76.1 us (551.2 GB/s); `sh1` 24.5 us (482.0 GB/s); `sh2` 23.9 us
    (493.7 GB/s); `gate` 8.5 us (463.5 GB/s); `head` (`q6_k`, 129,280 x 5,120)
    1,022.7 us (530.9 GB/s); 6 routed UD-IQ1_M experts 132.8 us (324.7 GB/s);
    signal round trip 136.1 us.
  - Prefill GEMM (1,024 rows): `wq_a` 314.7 us (42.6 TFLOPS), `wq_b` 1,929.4 us
    (44.5 TFLOPS), `wkv` 250.5 us (21.4 TFLOPS), `wo_a` 1,790.3 us
    (38.4 TFLOPS), `wo_b` 1,880.0 us (45.7 TFLOPS), `sh1` 593.7 us
    (40.7 TFLOPS), `sh2` 548.9 us (44.0 TFLOPS), `gate` 171.8 us (23.4 TFLOPS).
  - Clock-idle check (`6 x wq_a`): 97.4 us after 0 ms idle, 176.9 us after 3 ms
    idle, and 121.7 us after 3 ms kept busy.
- **MXFP4 (`3,640` ceiling, cool GPU):**
  - `head` (`bf16`, 129,280 x 5,120) 2,538.9 us (521.4 GB/s); 6 routed MXFP4
    experts 243.7 us (462.8 GB/s); `wo_b` (1,024 rows) 1,876.3 us
    (45.8 TFLOPS); signal round trip 135.4 us.
  - Multi-row batch scaling (`2, 4, 8` rows vs 1 row): `wo_a`
    `0.99x, 1.21x, 2.94x`; `wq_b` `1.02x, 1.21x, 2.03x`; `gate`
    `1.08x, 1.21x, 1.70x`.

### Multi-request passes (`model_deepseek_passes`, UD-IQ1_M)

| Cap | Prompt / decode / rows | Slot ceiling | Sequential (GPU busy) | Interleaved (GPU busy) | Worst slowdown | Evictions |
|---|---|---|---|---|---|---|
| 40 GiB | 1,024 / 16 / 4 | 4,141 | 44.77 s (12.92 s) | 46.07 s (13.11 s) | 1.77x (pass 0: 25.13 to 44.46 s) | 70,955 |
| 52 GiB | 64 / 64 / 1 | 5,383 | 6.69 s (4.13 s) | 6.03 s (4.10 s) | 1.80x (pass 1: 2.88 to 5.20 s) | 5,145 |
| 64 GiB | 64 / 64 / 1 | 6,626 | 5.83 s (3.93 s) | 4.79 s (3.90 s) | 1.69x (pass 1: 2.42 to 4.09 s) | 3,693 |
| 52 GiB | 128 / 32 / 4 | 5,383 | 15.44 s (6.59 s) | 15.35 s (6.47 s) | 1.52x (pass 1: 6.33 to 9.60 s) | 25,033 |
| 64 GiB | 128 / 32 / 4 | 6,626 | 12.83 s (6.41 s) | 11.97 s (6.21 s) | 1.50x (pass 1: 5.15 to 7.71 s) | 17,725 |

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
