# DeepSeek V4.1 Flash: speed

Measured on 2026-11-29 on an Apple M5 Max with 128 GiB of unified memory,
under macOS 27.2.1.

## Setup

- The model: DeepSeek V4.1 Flash (`deepseek-ai/DeepSeek-V4.1-Flash-1017`),
  measured with Unsloth's UD-IQ1_M GGUF routed experts and with the
  checkpoint's native MXFP4 routed experts.
- Settings: `ctx` 16,384, `lookup` 15, `memory` 64 GiB, `reserve` 2 GiB,
  greedy decoding (temperature 0), thinking off, dependency-pruned prefills on
  (default).
- About 49 to 53 GiB was free before each run, so the expert cache held
  4,125 to 5,333 UD-IQ1_M slots (38.6 to 47.4 GiB) or 2,565 MXFP4 slots
  (45.1 GiB).
- Prefill runs used `build/eremite --raw -f src/engine/memory.c` (11,216
  prompt tokens, cold expert cache).
- Decoding runs used `build/eremite` on a 27-token C implementation prompt
  generating 256 tokens from a cold expert cache, both without drafting
  (`draft` 0) and with DSpark speculative drafting (`draft` 3).
- Multi-request runs used `build/tests/model-passes --text src/engine/memory.c
  --tokens 1024 --decode 16 --rows 4 --no-garbage --phases --memory 40`
  (4,141 UD-IQ1_M slots, 40.0 GiB cap).

## Results

### Single-request CLI (`build/eremite`)

| Experts | Prefill (11,216 tokens) | Decode (256 tokens, `draft` 0) | Decode (256 tokens, `draft` 3) |
|---|---|---|---|
| UD-IQ1_M | 857.5 token/s (13.08 s, GPU 8.59 s, 122.6 GB read) | 24.1 token/s (10.60 s, GPU 6.85 s, 94.7% hits) | 28.8 token/s (8.90 s, GPU 5.76 s, 92.4% hits) |
| MXFP4 | 492.0 token/s (22.80 s, GPU 14.09 s, 267.8 GB read) | — | — |

- Dependency-pruned prefill computes 29,552 decoder row-layers on the
  11,216-token prompt (pruning per layer across layers 21 to 39) while keeping
  every output byte identical to unpruned prefill.
- With `draft` 3 on UD-IQ1_M, DSpark kept 1.72 drafts per speculative pass
  (93 passes; 2.1 ms/token drafting time) and reduced GPU time for 256 tokens
  from 6.85 s to 5.76 s.

### Kernel micro-benchmark (`build/eremite --bench --memory 64 --reserve 2`, UD-IQ1_M)

- Multi-row batch scaling (`2, 4, 8` rows vs 1 row): `wo_a` (grouped FP8)
  `1.02x, 1.24x, 3.08x`; `wq_b` (FP8) `1.00x, 1.18x, 2.00x`; `gate` (BF16)
  `1.06x, 1.22x, 1.71x`.
- Single-row decode kernels: `head` (`q6_k`, 129,280 x 5,120) 996.7 us
  (544.8 GB/s); 6 routed UD-IQ1_M experts 130.6 us (330.3 GB/s); `wo_b` (FP8)
  73.6 us (569.6 GB/s).
- Prefill GEMM (1,024 rows): `wo_a` 1,793.1 us (38.3 TFLOPS), `wo_b`
  1,855.4 us (46.3 TFLOPS), `wq_b` 1,939.6 us (44.3 TFLOPS).

### Multi-request passes (`build/tests/model-passes`, UD-IQ1_M, 40 GiB cap)

- Two 4-row jobs (1,024 and 683 prompt tokens per row, 16 decoded tokens per
  row) ran in 44.90 s sequentially (GPU busy 12.72 s) and 47.26 s interleaved
  with exact bit-for-bit logit equality across every step.
- Single-step batch decoding supports up to 8 sequences per call (`BATCH_ROWS
  = 8`) with bit-exact equality against single-sequence decoding.

## Limits

- Decoding speed depends strongly on available RAM and the resulting expert
  cache hit rate. Runs with more free memory retain more routed experts and
  decode faster.
- Greedy decoding only. Non-zero temperature changes speculative draft
  acceptance rates.
