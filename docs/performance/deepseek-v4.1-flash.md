# DeepSeek V4.1 Flash performance

## Flash-1214 on Apple M5 Max

The release CLI used the native MXFP4 experts from
`deepseek-ai/DeepSeek-V4.1-Flash-1214` on a 128 GiB M5 Max under
macOS 27.2.1. Each run started a new process with an empty expert
cache and generated 512 tokens. The measurements below are from
2026-12-14.

### One request with a fixed expert memory budget

Two runs of the C review held expert memory at 58.0 GiB throughout
decoding. Both returned the same 512-token output. The draft-enabled
run reserved 384 slots for DSpark and used 2,916 for backbone experts.
Context lookup made no proposals. Verification evaluated 602 backbone
rows for 512 emitted tokens. Each mode ran once.

| Mode | Scored slots | Pinned slots | Decode tokens/s | Prefill tokens/s | Expert MB/token | Read wait ms/token |
|---|---:|---:|---:|---:|---:|---:|
| `--draft 0 --lookup off` | 3,300 | 0 | 14.26 | 594.46 | 586.46 | 39.59 |
| `--draft 5 --lookup 15` | 2,916 | 384 | 12.58 | 591.78 | 748.67 | 49.69 |

The plain run read 236.68 GB of experts in prefill and 300.27 GB
during decode. The draft-enabled run read 236.81 and 383.32 GB.
Neither run reported compression or swap-outs. These timings include
the online predictor. They do not measure a change in the cache policy.

### Plain decoding at 3,300 expert slots

Both builds used `--draft 0 --lookup off`. Each emitted token took one
backbone row. The control used repeated prompt demand, cache turnover
and online prefetch estimates. The updated policy also used route
history, transfer progress and a correction for each expert. Both
builds in this comparison used a temporary ceiling of 3,300 slots (58.0 GiB) and stayed
at this capacity throughout decoding. Normal memory guards remained
active. The production cache adapts to available memory.

| Prompt | Policy | Expert MB/token | Decode tokens/s | Prefill tokens/s | Prefill GB | Read wait ms/token | GPU ms/token |
|---|---|---:|---:|---:|---:|---:|---:|
| C review | Control | 599.51 | 13.63 | 504.98 | 247.77 | 39.57 | 35.08 |
| C review | Updated | 587.23 | 13.84 | 500.24 | 236.91 | 39.10 | 34.80 |
| Rust LRU | Control | 619.90 | 13.11 | 7.59 | 76.50 | 42.50 | 32.64 |
| Rust LRU | Updated | 609.51 | 13.72 | 8.20 | 72.93 | 40.14 | 33.96 |

Each row represents one run. The updated C review ran immediately
before its control after a file cache purge. The short control ran
earlier at the same capacity. On the C review, decode reads fell
from 306.95 to 300.66 GB and throughput rose by 1.5%. Both builds
had 12.3 late useful forecasts per token. Ready forecasts fell from
about 1.6 to 1.4. Prefill slowed by 0.9% (22.30 to 22.51 seconds).
Both prefills recorded 14.98 seconds of GPU time. Read wait rose
from 6.34 to 7.89 seconds. These samples do not establish a
repeatable speedup or prefill parity.

### Measurement method

The common flags were `--memory 100 --reserve 2 --ctx 1048576
--think 75 -t 1 --top-p 1 --seed 42 -n 512 -f /dev/stdin`. The CLI
applied the chat template. Each instruction ended with a newline.

| Prompt | Rendered tokens | Instruction | Appended input |
|---|---:|---|---|
| C review | 11,259 | `Review this C code for memory management issues and explain your recommendations.` | `git show b55bd41:tests/fixtures/bench_prompt.txt` |
| Rust LRU | 46 | `Implement a thread-safe LRU cache in Rust with tests. Explain your design.` | None |
| Rust review | 10,865 | `Review this Rust code for correctness and describe your findings.` | `git show 72ae064:core/src/engine/io.rs` |

Prefill divides all rendered prompt tokens by wall time through the
final layer, next-token logits and any draft-state preparation. It
includes expert reads and GPU waits. Loading and tokenization finish
before timing. Exact dependency pruning skips rows with no effect on
the result. Decode divides emitted tokens by elapsed wall time since
prefill, including sampling and output.

Expert MB/token divides the expert store's decode read bytes by
emitted tokens in decimal units. This includes completed pieces of
cancelled reads and excludes non-expert traffic. Read wait and GPU
time can overlap.

### Cache pressure and draft verification

The following runs used the route history and transfer estimates
without the per-expert correction. Each cell shows both runs in time
order. At 2,048 slots the updated policy ran first and last. Elsewhere
the control ran first and last. No file cache purge separated the runs
of each comparison. Only the draft comparison used `--draft 5 --lookup 15`
on both sides. Its 384 pinned draft slots are separate from scored slots.

| Input | Scored slots | Build | MB/token | Decode tokens/s | Prefill tokens/s |
|---|---:|---|---:|---:|---:|
| C review | 2,048 | Control | 975.86, 975.78 | 10.51, 10.52 | 575.48, 509.43 |
| C review | 2,048 | Route history and transfer progress | 960.90, 961.09 | 10.71, 10.69 | 601.01, 543.60 |
| C review | 2,544–2,560 | Control | 786.70, 786.64 | 12.05, 12.08 | 574.78, 551.65 |
| C review | 2,560 | Route history and transfer progress | 773.59, 773.20 | 11.82, 12.10 | 599.72, 484.92 |
| C with drafts | 1,920 | Control | 1,131.64, 1,127.13 | 9.90, 9.89 | 572.61, 538.92 |
| C with drafts | 1,920 | Reduced draft work | 1,113.38, 1,091.84 | 9.88, 9.95 | 433.87, 520.79 |
| Rust review | 2,304 | Control | 830.88, 830.21 | 11.55, 11.69 | 559.68, 469.20 |
| Rust review | 2,304 | Route history and paired FP8 | 823.89, 823.46 | 11.34, 11.43 | 413.04, 461.32 |

The last 2,560-slot control briefly dropped to 2,544 slots. On the
Rust review, both phases slowed despite a 12 GB reduction in prefill
reads. GPU prefill time varied from 8.16 to 16.14 seconds in the
controls and from 16.59 to 19.45 seconds with paired FP8. These
comparisons include the cache changes. They do not isolate the shader.
The slowest short screening run at 3,300 slots decoded at 9.66 tokens/s.
It used a different transfer estimate and took 54.77 ms of GPU time
per token, against 32.64 in the short control.

### Isolated optimizations with adaptive memory

The baseline was revision `72ae064`. Each individual build added one
change to that revision. All builds in this comparison used
`--draft 5 --lookup 15`. Rates are tokens per second. The three values
in each row are in run order. Final slots count scored experts only.
Available memory varied, so slot differences affect attribution.

| Build | Prompt tokens | Prefill runs | Median prefill | Decode runs | Median decode | Final slots |
|---|---:|---|---:|---|---:|---|
| Baseline | 46 | 6.18 / 6.17 / 6.20 | 6.18 | 14.86 / 14.69 / 14.78 | 14.78 | 3,803 / 3,704 / 3,789 |
| Expert cache | 46 | 6.89 / 6.87 / 6.84 | 6.87 | 14.52 / 13.77 / 15.34 | 14.52 | 3,683 / 3,601 / 3,932 |
| DSpark confidence | 46 | 6.14 / 6.15 / 6.18 | 6.15 | 14.61 / 14.55 / 15.15 | 14.61 | 3,678 / 3,686 / 3,894 |
| Prefill | 46 | 7.05 / 7.04 / 7.01 | 7.04 | 14.04 / 15.13 / 13.11 | 14.04 | 3,697 / 3,849 / 3,312 |
| Combined | 46 | 7.06 / 7.08 / 7.05 | 7.06 | 13.00 / 13.93 / 13.85 | 13.85 | 3,329 / 3,658 / 3,769 |
| Baseline | 11,259 | 536.51 / 536.50 / 370.88 | 536.50 | 14.09 / 14.72 / 12.52 | 14.09 | 3,624 / 3,661 / 3,523 |
| Expert cache | 11,259 | 540.81 / 541.79 / 526.17 | 540.81 | 13.19 / 13.13 / 13.08 | 13.13 | 3,450 / 3,427 / 3,482 |
| DSpark confidence | 11,259 | 536.57 / 536.23 / 522.14 | 536.23 | 14.92 / 14.78 / 12.50 | 14.78 | 3,762 / 3,753 / 3,179 |
| Prefill | 11,259 | 558.62 / 556.38 / 559.54 | 558.62 | 14.38 / 14.79 / 13.32 | 14.38 | 3,562 / 3,673 / 3,332 |
| Combined | 11,259 | 561.36 / 559.09 / 554.77 | 559.09 | 13.55 / 13.53 / 12.16 | 13.53 | 3,557 / 3,500 / 3,129 |

The expert cache used prompt frequency and prediction accuracy by
layer and rank. DSpark used conditional acceptance and measured
verification time to choose a prefix. Prefill skipped redundant
predictions, trimmed feed-forward work and shared attention buffers
with Engram and routed experts. Both the cache and prefill builds
limited prompt predictions to the number of experts a row could use.

On the C review, the combined build reduced median prefill reads from
263.85 to 253.01 GB and resizable workspace from 8.11 to 5.56 GB.
Median decode reads rose from 371.21 to 389.36 GB. The slowest
combined decode was 12.16 tokens/s. This comparison predates online
per-expert prediction.

### Read traffic and prefetch timing

With drafting off, 3,172 correct C review predictions issued just
before routing all arrived late. Of those, 3,117 had finished no
pieces by selection. One-layer forecasts completed 25.8% of their
pieces on average, and two-layer forecasts completed 64.7%. The
corresponding Rust LRU averages were 24.6% and 64.9%. These
instrumented runs are excluded from the timing tables.

A replay of 512 plain decode steps on the C review used 3,300 slots.
With perfect knowledge of the current and next 15 steps the simulation
read 509.8 MB/token. At a 24-step window it read 481.9 MB/token.
These figures count 18,800,640 payload bytes per miss and exclude
alignment, extra predictions and GPU holds. They describe this replay
only. The runtime uses completed observations.

### Output checks

All 48 runs in the route history and transfer progress comparisons,
including four diagnostics, matched the output hash for their input.
All 30 runs in the isolated optimization comparison also matched
their baseline. The CLI hashes cover the emitted bytes including the
final newline.

| Input | Output SHA-256 |
|---|---|
| C review | `284037b6cd80fe001b2958d5de2b5725112578f0deb3dbbe8268a2524c94466a` |
| Rust LRU | `3bd1b7a7a2ff2deb86a5a6a7565c88f4cdad268113742e5c2aecffbabb29728c` |
| Rust review | `3f9c0bd052952923c2bc3cec965f7ff047f6394abdc7b4d49f958d9dbc408413` |

The native checkpoint test compared full and dependency-pruned prefill
on 8,192 tokens with a 1,024-token prefix, using `EREMITE_MEMORY_GIB=48`,
`EREMITE_PRUNE_WIDE=1` and `EREMITE_PRUNE_RESUME=1`. It found zero differing
bytes in logits, saved state, the prefix, global attention pages,
continuation and resumed logits. Draft IDs matched. For widths one
through four, all 1,292,800 returned FP32 draft logit bit patterns
matched the same rows in the full five-row block. Verification and
acceptance reproduced all 1,253,376 ring values across six acceptance
lengths. These checks compare execution paths within the same build.

## Flash-1017 performance on 2026-12-05

Measured on 2026-12-05 on an Apple M5 Max with 128 GiB of unified memory,
under macOS 27.2.1.

### Setup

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

### Results

#### Single-request CLI (`build/eremite`, 64 GiB cap)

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

#### Kernel micro-benchmark (`build/eremite --bench --memory 64 --reserve 2`)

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

#### Multi-request passes (`model_deepseek_passes`, UD-IQ1_M)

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

### Limits

- Decoding and multi-request speeds depend strongly on available RAM and the
  resulting expert cache hit rate. Runs with more free memory retain more
  routed experts and run faster.
- Sustained back-to-back runs reduce GPU clock speeds thermally, widening GPU
  busy times between cool and warm runs.
- Greedy decoding only. Non-zero temperature changes speculative draft
  acceptance rates.
