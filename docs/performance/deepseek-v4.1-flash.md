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
- About 70 to 75 GiB was free before each run, so the expert cache held up to
  6,571 UD-IQ1_M slots (56.7 GiB) or 3,184 MXFP4 slots (56.0 GiB).
- Prefill runs used `build/eremite --raw -f tests/fixtures/bench_prompt.txt`
  (11,216 prompt tokens, cold expert cache).
- Decoding runs used `build/eremite` on a 29-token C implementation prompt
  generating 256 tokens from a cold expert cache, both without drafting
  (`draft` 0) and with DSpark speculative drafting (`draft` 3).
- Multi-request runs used `build/tests/model-passes --text tests/fixtures/bench_prompt.txt
  --no-garbage --phases` at 40 GiB cap (`--tokens 1024 --decode 16 --rows 4`,
  4,141 UD-IQ1_M slots) and 64 GiB cap (`--tokens 64 --decode 64 --rows 1` and
  `--tokens 128 --decode 32 --rows 4`, 6,626 UD-IQ1_M slots).

## Results

### Single-request CLI (`build/eremite`)

| Experts | Prefill (11,216 tokens) | Decode (256 tokens, `draft` 0) | Decode (256 tokens, `draft` 3) |
|---|---|---|---|
| UD-IQ1_M | 849.9 token/s (13.20 s, GPU 8.60 s, 122.6 GB read) | 25.1 token/s (10.19 s, GPU 6.87 s, 95.5% hits) | 29.6 token/s (8.64 s, GPU 5.60 s, 94.3% hits) |
| MXFP4 | 492.0 token/s (22.80 s, GPU 14.09 s, 267.8 GB read) | — | — |

- Dependency-pruned prefill computes 29,552 decoder row-layers on the
  11,216-token prompt (pruning per layer across layers 21 to 39) while keeping
  every output byte identical to unpruned prefill.
- With `draft` 3 on UD-IQ1_M, DSpark chooses the draft count dynamically based
  on measured pass speed: runs settle between 29.6 token/s (8.64 s, GPU 5.60 s)
  and 33.1 token/s (7.73 s, GPU 5.07 s, 1.62 drafts kept per pass) depending on
  early cold-cache read timing.

### Kernel micro-benchmark (`build/eremite --bench --memory 64 --reserve 2`, UD-IQ1_M)

- Multi-row batch scaling (`2, 4, 8` rows vs 1 row): `wo_a` (grouped FP8)
  `1.01x, 1.23x, 3.10x`; `wq_b` (FP8) `1.00x, 1.19x, 2.02x`; `gate` (BF16)
  `1.09x, 1.21x, 1.70x`.
- Single-row decode kernels: `head` (`q6_k`, 129,280 x 5,120) 999.4 us
  (543.3 GB/s); 6 routed UD-IQ1_M experts 132.9 us (324.5 GB/s); `wo_b` (FP8)
  74.6 us (562.5 GB/s).
- Prefill GEMM (1,024 rows): `wo_a` 1,764.1 us (39.0 TFLOPS), `wo_b`
  1,837.6 us (46.7 TFLOPS), `wq_b` 1,910.1 us (45.0 TFLOPS).

### Multi-request passes (`build/tests/model-passes`, UD-IQ1_M)

- Tight-memory 4-row jobs (40 GiB cap; 1,024 and 683 prompt tokens per row, 16
  decoded tokens per row) ran in 47.75 s sequentially (GPU busy 12.83 s) and
  46.78 s interleaved (GPU busy 14.22 s) with exact bit-for-bit logit equality
  across every step.
- Single-row jobs (64 GiB cap; 64 and 43 prompt tokens, 64 decoded tokens) ran
  in 5.33 s sequentially (GPU busy 3.90 s) and 4.84 s interleaved (GPU busy
  3.87 s).
- Four-row jobs (64 GiB cap; 128 and 86 prompt tokens per row, 32 decoded
  tokens per row) ran in 12.83 s sequentially (GPU busy 6.45 s) and 11.91 s
  interleaved (GPU busy 6.27 s).
- Single-step batch decoding supports up to 8 sequences per call (`BATCH_ROWS
  = 8`) with bit-exact equality against single-sequence decoding.

## Limits

- Decoding speed depends strongly on available RAM and the resulting expert
  cache hit rate. Runs with more free memory retain more routed experts and
  decode faster.
- Greedy decoding only. Non-zero temperature changes speculative draft
  acceptance rates.
