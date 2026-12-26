# DeepSeek V4.1 Flash performance

Start with the [results](#regression-checks-against-the-original-engines)
for native and GGUF weights. Earlier studies cover
[GGUF expert overrides](#gguf-expert-overrides-at-80-gib),
[64 GiB versus 80 GiB](#gguf-at-64-gib-versus-80-gib) and
[sustained decode](#sustained-decode-with-long-prompts). The
[longer verification runs](#verification-over-longer-generations) isolate
kernel changes from variation between launches.

The native server measurements below used DeepSeek V4.1 Flash-1214
with MXFP4 experts and **reasoning effort 75** on December 18, 2026.
See the [setup](#setup) and [measurement method](#method).

Each row covers one request. Plain disables drafting and lookup.
Draft allows up to five proposed tokens with lookup off.
Draft + lookup also allows up to 15 tokens copied from earlier context.

**Decode mean** covers the whole decode, including reasoning. **5 s high**
is the fastest [sampled interval](#five-second-samples) of about five seconds
within that request. A dash means no full interval was available.

The [model memory budget](../server.md#memory) sets an upper limit.
Eremite adjusts its expert cache to available RAM, so it may use less.

Model memory and expert slot medians cover decode. Peaks are the
highest samples during the whole request. The process footprint
includes server overhead.

[Expert reads](../server.md#throughput) cover target decoding and
verification. They exclude prefill, draft preparation and embedding reads.

**Draft acceptance** measures how often the target model kept tokens
from the draft head. **Lookup acceptance** covers tokens copied from
earlier context. Each rate divides tokens accepted by tokens offered
for verification from that source over the whole request. Candidates
discarded before verification do not count.

To calculate a source’s **share of output**, divide its accepted tokens
by all generated tokens, including reasoning.

| Workload | Prompt (tokens) | Reused (tokens) | Generated (tokens) | Reasoning (tokens) | End |
| --- | ---: | ---: | ---: | ---: | --- |
| Rust KV implementation | 9,670 | 0 | 4,096 | 4,096 | Limit |
| ICQ question | 642 | 28 | 322 | 242 | Natural stop |
| Python completion | 8,611 | 28 | 4,096 | 4,096 | Limit |

The reasoning count comes from the API. The Rust task asks for a
copy-on-write key/value (KV) cache. The Python task asks for 56 missing
lines in a quantization module. Only the ICQ question produced answer text.

## 100 GiB model budget

| Workload | Mode | Prefill (tokens/s) | Decode mean (tokens/s) | 5 s high (tokens/s) |
| --- | --- | ---: | ---: | ---: |
| Rust KV implementation | Plain | 390.12 | 20.12 | 22.40 |
|  | Draft | 390.49 | 21.33 | 25.02 |
|  | Draft + lookup | 390.56 | 21.45 | 25.21 |
| ICQ question | Plain | 72.55 | 14.60 | 16.24 |
|  | Draft | 71.05 | 16.81 | 19.88 |
|  | Draft + lookup | 71.18 | 16.70 | 19.50 |
| Python completion | Plain | 435.96 | 17.55 | 20.51 |
|  | Draft | 434.32 | 21.81 | 30.15 |
|  | Draft + lookup | 448.39 | 21.07 | 27.71 |

| Workload | Mode | Model median (GiB) | Model peak (GiB) | Process peak (GiB) | Expert slots | Expert reads (MB/token) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Rust KV implementation | Plain | 99.997 | 99.999 | 101.67 | 5,360 | 214.5 |
|  | Draft | 99.991 | 99.997 | 100.86 | 5,103 | 249.4 |
|  | Draft + lookup | 99.991 | 99.999 | 100.88 | 5,101 | 249.7 |
| ICQ question | Plain | 99.989 | 99.995 | 101.67 | 5,359 | 525.5 |
|  | Draft | 100.000 | 100.000 | 100.86 | 5,075 | 611.4 |
|  | Draft + lookup | 99.984 | 99.989 | 100.88 | 5,072 | 621.3 |
| Python completion | Plain | 99.993 | 99.998 | 101.18 | 5,358 | 306.1 |
|  | Draft | 99.987 | 99.994 | 100.86 | 5,055 | 362.0 |
|  | Draft + lookup | 99.989 | 99.997 | 100.62 | 5,055 | 372.2 |

| Workload | Mode | Draft acceptance | Lookup acceptance |
| --- | --- | ---: | ---: |
| Rust KV implementation | Draft | 78.8% (1,716 of 2,179 offered tokens) | Off |
|  | Draft + lookup | 78.7% (1,713 of 2,178 offered tokens) | 50.0% (2 of 4 offered tokens) |
| ICQ question | Draft | 71.8% (201 of 280 offered tokens) | Off |
|  | Draft + lookup | 72.3% (193 of 267 offered tokens) | 43.8% (7 of 16 offered tokens) |
| Python completion | Draft | 84.0% (2,533 of 3,014 offered tokens) | Off |
|  | Draft + lookup | 81.5% (1,946 of 2,387 offered tokens) | 75.3% (576 of 765 offered tokens) |

## 80 GiB model budget

| Workload | Mode | Prefill (tokens/s) | Decode mean (tokens/s) | 5 s high (tokens/s) |
| --- | --- | ---: | ---: | ---: |
| Rust KV implementation | Plain | 371.20 | 18.22 | 20.49 |
|  | Draft | 368.38 | 18.64 | 22.46 |
|  | Draft + lookup | 368.75 | 18.88 | 22.71 |
| ICQ question | Plain | 54.27 | 13.23 | 14.92 |
|  | Draft | 62.20 | 14.16 | 17.02 |
|  | Draft + lookup | 62.28 | 14.11 | 16.26 |
| Python completion | Plain | 366.22 | 15.66 | 19.10 |
|  | Draft | 398.66 | 17.98 | 24.93 |
|  | Draft + lookup | 397.52 | 17.48 | 23.85 |

| Workload | Mode | Model median (GiB) | Model peak (GiB) | Process peak (GiB) | Expert slots | Expert reads (MB/token) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Rust KV implementation | Plain | 79.987 | 79.999 | 81.76 | 4,148 | 338.9 |
|  | Draft | 79.997 | 79.999 | 80.84 | 3,891 | 389.8 |
|  | Draft + lookup | 79.998 | 79.999 | 80.85 | 3,889 | 389.7 |
| ICQ question | Plain | 79.995 | 79.995 | 81.76 | 4,148 | 697.7 |
|  | Draft | 79.989 | 79.993 | 80.84 | 3,863 | 808.3 |
|  | Draft + lookup | 79.990 | 79.996 | 80.85 | 3,861 | 813.0 |
| Python completion | Plain | 79.998 | 80.000 | 80.90 | 4,147 | 467.6 |
|  | Draft | 79.994 | 79.997 | 80.86 | 3,842 | 553.9 |
|  | Draft + lookup | 79.995 | 79.997 | 80.49 | 3,843 | 569.6 |

| Workload | Mode | Draft acceptance | Lookup acceptance |
| --- | --- | ---: | ---: |
| Rust KV implementation | Draft | 81.3% (1,568 of 1,929 offered tokens) | Off |
|  | Draft + lookup | 81.3% (1,558 of 1,916 offered tokens) | 50.0% (2 of 4 offered tokens) |
| ICQ question | Draft | 73.7% (199 of 270 offered tokens) | Off |
|  | Draft + lookup | 75.2% (191 of 254 offered tokens) | 43.8% (7 of 16 offered tokens) |
| Python completion | Draft | 87.0% (2,445 of 2,810 offered tokens) | Off |
|  | Draft + lookup | 85.2% (1,840 of 2,160 offered tokens) | 74.4% (582 of 782 offered tokens) |

## GGUF expert overrides at 80 GiB

This separate CLI comparison used Flash-1214 on an M5 Max with 128 GiB
of unified memory. [GGUF overrides](../server.md#deepseek-gguf-experts)
replace the routed experts and, in both sets tested here, the output head.
The checkpoint still supplies the draft stages. UD-IQ1_M mixes IQ1_S
and IQ2 variants. UD-Q2_K_XL mixes IQ2, IQ3 and MXFP4. The names do
not specify the encoding of every tensor.

Each run started a new release process with an empty expert cache.
The model budget was 80 GiB, with 2 GiB reserved for other apps. Inputs
were the [Rust and ICQ prompts](#prompt-selection) with effort 75,
temperature 1, top-p 1, seed 42, up to five drafts and 15 lookup tokens.
Rust processed 9,670 prompt tokens and generated 512. ICQ processed 642
and generated 256. These runs include reasoning and stop at a fixed
length. They do not measure answer quality or reuse a server session.

| Request | Weights | Prefill tokens/s | Decode tokens/s | Expert MB per output token |
| --- | --- | ---: | ---: | ---: |
| Rust | Native MXFP4 | 576.22 | 16.90 | 474.5 |
| Rust | UD-Q2_K_XL | 712.26 | 25.76 | 237.9 |
| Rust | UD-IQ1_M | 777.75 | 31.05 | 82.6 |
| ICQ | Native MXFP4 | 48.81 | 16.65 | 624.0 |
| ICQ | UD-Q2_K_XL | 69.57 | 27.23 | 256.5 |
| ICQ | UD-IQ1_M | 97.98 | 40.41 | 81.7 |

Native is one reference run per input. Each GGUF rate is the mean of
two requests. The comparison used both execution orders. The original
cache allocated the largest layer's buffer size for each new prompt
expert. Exact GGUF routing now allocates the size the layer needs and
keeps the largest-layer reservation for admission. The cache also skips
speculative allocations that exceed the remaining budget.

| Request | Weights | Original decode tokens/s | Mean prefill change | Mean decode change | Expert bytes/token change |
| --- | --- | ---: | ---: | ---: | ---: |
| Rust | UD-Q2_K_XL | 25.14 | +1.8% | +2.5% | −7.6% |
| Rust | UD-IQ1_M | 30.97 | −0.6% | +0.3% | −25.4% |
| ICQ | UD-Q2_K_XL | 25.57 | −0.2% | +6.5% | −11.8% |
| ICQ | UD-IQ1_M | 34.96 | +0.2% | +15.6% | −28.2% |

Across the eight pairs, dividing total tokens by total time in each
phase gave 0.4% higher prefill throughput and 4.2% higher decode
throughput. Total process time including startup changed by less than
0.1%. The worst pair was IQ1_M on Rust. Prefill throughput fell 8.4%
and decode fell 2.2%. GPU time varied between runs. The reduction in
expert traffic was more consistent than the speed change.

Each pair produced identical output bytes within its weight format.
Separate checks compared logit fingerprints on the first 96 Rust and
128 ICQ tokens. Both sets also passed serial versus speculative checks
through 16 rows, including rejection and continuation. Set
`EREMITE_EXPERTS` to the matching GGUF shard alongside
`EREMITE_CHECKPOINT` for the [verification test](../../.agents/skills/eremite-checks/SKILL.md#checkpoints).

### GGUF at 64 GiB versus 80 GiB

The 64 GiB budget left about 55.45 GiB for the expert cache, down from
71.45 GiB at 80 GiB. Decode averaged about 30.5 tokens/s with UD-IQ1_M
and 22–23 tokens/s with UD-Q2_K_XL at 64 GiB.

Both budgets used the same Flash-1214 checkpoint, GGUF sets, hardware,
[inputs and sampling settings](#gguf-expert-overrides-at-80-gib).
The 2 GiB system reserve was separate from the model budget. The eight
64 GiB requests ran in two opposite orders. Each cell is the mean of
two fresh CLI processes. The 80 GiB measurements came from earlier
sessions with the same inference code. The IQ1_M references are the
controls from the later kernel study, so their timings differ from
the original cache comparison above.

| Weights | Request | Budget | Prefill tokens/s | Decode tokens/s | Decode expert hits | Expert MB per output token |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| UD-IQ1_M | Rust | 64 GiB | 794.82 | 30.46 | 96.4% | 135.8 |
| UD-IQ1_M | Rust | 80 GiB | 758.21 | 29.91 | 98.0% | 82.8 |
| UD-IQ1_M | ICQ | 64 GiB | 97.67 | 30.56 | 95.7% | 159.5 |
| UD-IQ1_M | ICQ | 80 GiB | 97.86 | 37.77 | 97.5% | 82.1 |
| UD-Q2_K_XL | Rust | 64 GiB | 706.49 | 22.34 | 93.6% | 341.6 |
| UD-Q2_K_XL | Rust | 80 GiB | 712.26 | 25.76 | 95.5% | 237.9 |
| UD-Q2_K_XL | ICQ | 64 GiB | 69.51 | 23.05 | 92.3% | 407.8 |
| UD-Q2_K_XL | ICQ | 80 GiB | 69.57 | 27.23 | 95.0% | 256.5 |

Reducing the budget removed about a quarter of the cached backbone
experts. IQ1_M ended with 6,032–6,057 slots at 64 GiB and 7,989–8,070
at 80 GiB. Q2_K_XL ended with 4,127–4,133 and 5,502–5,505 respectively.
Even a small drop in hit rate increased disk reads per token by 44–94%.

At 64 GiB, Q2_K_XL decoded 13.3% more slowly on Rust and 15.4% more
slowly on ICQ. IQ1_M lost 19.1% on ICQ. Its Rust rates ranged from
27.74 to 33.17 tokens/s at 64 GiB and 28.06 to 31.75 at 80 GiB.
That variation exceeds the 1.8% difference between the means. The
data does not establish a Rust speedup from reducing memory.

Every 64 GiB output matched its 80 GiB reference byte for byte within
the same quantization, including reasoning. No 64 GiB run released
expert slots during decode or recorded swap-outs or memory compression.

### IQ1_M cache hits and decode speed

The CLI counts a prefetch as a hit even if the read is still in flight.
Each computed row selects six experts in each of 40 layers. A verification
pass can compute several rows, including rejected drafts. Experts shared
by rows can use the same buffer. The hit rate therefore does not give
the number of reads per output token.

With the same 80 GiB setup, a 768-token Rust run reported 98.2% hits
while reading about 70 MB per output token. Each emitted token required
about four demand reads and four speculative reads. About 1.7 of the
prefetched experts arrived late. The CPU waited for reads for about
three seconds during the entire decode. Some of that time overlapped
GPU work.

**One row at a time.** Counting each large matrix once gives a useful
bandwidth estimate for this particular set of weights.

| Target operation | Approximate GB per row |
| --- | ---: |
| Attention projections | 5.070 |
| Shared feed-forward experts | 1.417 |
| Six routed experts in each layer | 2.066 |
| Q6_K output projection | 0.543 |
| Total before other work | 9.095 |

The median of three device copy measurements was 443 GB/s, counting
reads and writes. At that rate the listed weights alone would take
20.5 ms per row, or about 49 rows/s. This is a bandwidth estimate.
Actual kernel bandwidth can differ from copy bandwidth. The estimate
excludes the KV cache, intermediate data, other weights, computation,
drafting and synchronization.

**Warm replay.** A separate test captured the routes for 16 fixed target
rows after a 32-token prefix. It held the 1,482 required experts in
memory and confirmed zero expert reads in the timed windows. The host
and GPU routing paths produced identical routes and logits. At one row
per step, the original implementation reached 38.9 rows/s with host
routing and 40.9 with GPU routing. At four rows per step it reached
78.5 and 80.1 rows/s. The GPU replay knew the required experts in
advance. Both paths excluded sampling and draft generation. Multiple
rows share weights, and a verified row need not become an emitted token.

**Kernel experiments.** Reusing input pairs for grouped projections,
reading the IQ1_S grid directly during decode and specializing the Q6_K
head reduced GPU time per emitted token by 3.0–4.3% when interleaved
with the original kernels. This test switched at pass boundaries in
16-token intervals and reversed the assignment on the second run.

| Input and output length | Original tokens/s | Trial tokens/s | Change |
| --- | ---: | ---: | ---: |
| Rust, 512 | 35.94 | 36.49 | +1.5% |
| Rust, 768 | 30.03 | 31.04 | +3.4% |
| ICQ, 256 | 39.53 | 40.61 | +2.7% |

Separate CLI launches in both orders did not show a consistent gain.
The trial changed mean decode throughput by −1.8%, −6.2% and +1.6%
on those three workloads, respectively. The worst paired prefill rate
fell 11.5% and the worst decode rate fell 12.6%. A grouped-only trial
also gave mixed results. Both trials were excluded from the default path.

## Regression checks against the original engines

On the 69,000-token Rust prompt, mean decode rose **14.38% for IQ1_M**
and **7.03% for Q2**. Native MXFP4 changed by **+0.12%**. Long-prompt
prefill was more variable. It averaged 14.24% slower for native MXFP4
and 5.21% slower for Q2. The largest paired declines were 23.16% for
native long-prompt prefill and 2.55% for IQ1_M decode on short Rust.

A is the original GGUF implementation or commit 9b75dc0 for native
MXFP4. All 107 compiler inputs to the reconstructed GGUF CLI matched
the original source hashes. B includes the revised projections, attention,
expert scheduling and draft policy. Both used identical instrumentation.
These timings precede the final code cleanup. After cleanup, all three
formats passed a separate 64 GiB correctness check covering serial
and speculative logits, rollback, continuation and reloading after
idle eviction.

Each build ran twice per workload on an M5 Max with 128 GiB of unified
memory, in AB and BA order. Each CLI launch started with an empty
expert cache. System file caches were purged between some batches.
Only complete pairs without an intervening purge count.

- **Model** — Flash-1214, 80 GiB budget, 2 GiB reserve.
- **Sampling** — seed 42, effort 75, temperature 1, top-p 1, five
  drafts and 15 lookup tokens.
- **Input** — 9,670 tokens for Rust, 642 for ICQ and 69,000 for Long Rust.
- **Rates** — arithmetic means in tokens/s. Worst is the lower of the
  two paired changes.

| Weights | Task | Output | Prefill A → B | Decode A → B | Decode change | Worst prefill | Worst decode |
|---|---|---:|---:|---:|---:|---:|---:|
| Native MXFP4 | Rust | 512 | 528.5 → 538.1 | 16.91 → 16.69 | -1.32% | -0.49% | -1.36% |
| UD-IQ1_M | Rust | 512 | 757.6 → 773.4 | 29.70 → 30.80 | +3.70% | +0.99% | -2.55% |
| UD-Q2_K_XL | Rust | 512 | 580.4 → 629.6 | 21.92 → 23.86 | +8.83% | +6.01% | +8.25% |
| Native MXFP4 | ICQ | 256 | 48.8 → 48.9 | 16.61 → 16.59 | -0.10% | +0.04% | -0.25% |
| UD-IQ1_M | ICQ | 256 | 98.2 → 98.5 | 38.23 → 44.53 | +16.47% | -0.16% | +14.75% |
| UD-Q2_K_XL | ICQ | 256 | 69.2 → 69.8 | 26.78 → 30.00 | +12.00% | +0.72% | +11.11% |
| Native MXFP4 | Long Rust | 2,048 | 816.3 → 700.0 | 17.70 → 17.72 | +0.12% | -23.16% | -1.61% |
| UD-IQ1_M | Long Rust | 2,048 | 875.8 → 878.1 | 27.86 → 31.86 | +14.38% | -3.95% | +13.68% |
| UD-Q2_K_XL | Long Rust | 2,048 | 871.5 → 826.1 | 23.05 → 24.67 | +7.03% | -16.66% | +6.42% |

All 18 pairs produced identical output bytes within their weight format.
Checks covered the final prefill logits and every committed target row,
including the next-token prediction at the generation limit. The short
pairs and long native pairs matched 8,718 rows byte for byte. The long
GGUF pairs matched SHA-256 digests of the full FP32 streams covering
8,196 rows. Each format also matched serial inference at verification
widths 1–16, including rejection, continuation and live cache contents.
Speculative proposals can differ.

### Native MXFP4 timing

Native inference keeps its own experts and output head. It shares
the FP8 and attention kernels. To isolate these kernels, two launches
alternated them at pass boundaries every 16 output positions and
reversed the assignments. The scheduler and cache were shared.
The prefill check ran both attention kernels on identical query tiles.
All tile outputs matched byte for byte.

| Rust input | Output | Decode A → B (tokens/s) | Change | GPU ms/token A → B | Prefill tiles | Attention time |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 9,670 | 512 | 17.35 → 17.53 | +1.06% | 30.64 → 29.59 | 116 | −18.7% |
| 69,000 | 2,048 | 17.94 → 18.16 | +1.21% | 31.87 → 30.75 | 410 | −18.4% |

The complete long prefill took 68.60 and 110.09 seconds on A, and
89.28 and 110.01 seconds on B. Faster attention alone cannot predict
whole-request throughput. These timings exclude the extra tile checks.

### Applying the changes to another checkpoint

Check the 40-layer schedule, 5,120-wide hidden state, 384 experts per
layer, tokenizer, Engram mapping and KV layout. Use
[GGUF overrides](../server.md#deepseek-gguf-experts) from the same
revision as the native checkpoint. The loader checks tensor types,
shapes and bounds but cannot verify that the revisions match.

Native scale expansion matched all 17,411,604,480 source bytes across
the backbone and draft experts. The bitmap represents exponent bytes
120 and 121. Other bytes are stored as exact exceptions or raw tiles.
If packing cannot fit at first load, the engine reads the original scale
planes. Fallback and reload both passed. A new distribution can reduce
the savings or prevent packing. Recheck throughput and draft acceptance
when changing checkpoints.

## Sustained decode with long prompts

These earlier CLI runs used the same hardware, budget and sampling
settings as the [comparison](#regression-checks-against-the-original-engines).
The [Rust task](#long-rust-tasks) followed a prefix from the engine's
memory, expert store and runtime source. Input token IDs matched at
each length. Different weight formats can produce different text.

**Tail** excludes the first 128-token interval. Each pass belongs to
the interval where it started. **Hit** includes late prefetches.
**Draft** counts the fraction of offered drafts accepted by the target.
Rates are tokens/s. Read waits can overlap GPU work.

| Prompt | Output | Weights | Prefill | Decode | Tail | Hit | Draft | Read wait ms/token |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 30,000 | 512 | MXFP4 | 547.74 | 17.02 | 17.54 | 92.9% | 85.1% | 29.22 |
| 30,000 | 512 | UD-IQ1_M | 1,099.42 | 37.36 | 37.44 | 97.9% | 77.0% | 4.49 |
| 69,000 | 1,024 | MXFP4 | 718.53 | 17.61 | 17.98 | 93.8% | 83.5% | 26.25 |
| 69,000 | 1,024 | UD-IQ1_M | 829.19 | 27.30 | 27.04 | 98.2% | 68.9% | 3.93 |
| 100,000 | 768 | MXFP4 | 958.28 | 17.00 | 17.22 | 93.1% | 86.0% | 29.45 |
| 100,000 | 768 | UD-IQ1_M | 807.34 | 30.04 | 29.78 | 97.7% | 77.7% | 4.86 |

At 69,000 tokens, IQ1_M spent 33.63 of 36.62 ms/token on the GPU.
Drafting and screening took 5.29 ms/token, including 1.78 ms/token
on proposals discarded before verification. These times overlap.
The 69,000-token controls ranged from 27.30 to 27.62 tokens/s, and
the 30,000-token controls from 29.05 to 37.36. Context length alone
does not predict speed. The first native 100,000-token run stopped
at the reserve. The table uses its completed retry.

### Expert reuse estimates

Similar past selections vote for experts used in the following rows.
The engine counts overlapping windows and visits each covered row
once. On Long Rust, all 438 updates matched the individual vote counts.
Counting took 12.3 ms instead of 68.5 ms across the whole decode,
saving at most 0.055 ms/token because the loop can overlap GPU work.

With only this change, IQ1_M at 30,000 tokens went from 29.33 to 28.78
tokens/s in one order and 31.87 to 36.96 in reverse. The worst decode
change was −1.9%. Even prefill rose at least 5.6%, though the change
only affects decode. These runs do not establish a sustained gain.

### Selection and draft experiments

Compacting masked blocks cut median selection time for 512 positions
from 101 to 23 microseconds per query at 69,000 tokens. Combined with
the vote change, mean decode fell 0.9% at 30,000 and 0.8% at 69,000.
The worst paired prefill and decode changes were −8.4% and −3.1%.
Switching paths during one 2,048-token generation at 30,000 input
tokens gave 27.89 and 27.92 tokens/s.

Another trial used measured pass time to choose widths, expanded
scratch space for five and six rows, and changed index scoring and
selection. A switched 69,000-token test went from 28.89 to 29.82
tokens/s. A separate 30,000-token run lost 23.4% prefill and 22.6%
decode. Neither trial entered the default path.

### Verification kernels at 69,000 tokens

The first revision used fixed five- and six-row FP8 projections and
one vocabulary row per SIMD group at those widths in the Q6_K head.
IQ1_S, IQ2_XXS, IQ2_XS and IQ2_S processed one routed row at a time,
sharing the lookup table to limit register use.

A and B below both used the combined vote count and UD-IQ1_M. B added
the first kernel revision. In two 1,024-token runs, alternating the
kernels in 16-token intervals raised pooled throughput from 28.54 to
30.49 tokens/s (+6.8%). GPU time fell from 31.75 to 29.28 ms/token.
B won all eight matched 128-token intervals.

Separate launches gave different results. **Low** is the slowest
128-token interval. The 2,048-token B runs also counted hypothetical
rejections without changing verification.

| Output | Order | Prefill A | Prefill B | Decode A | Decode B | Tail B | Low B |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | AB | 887.06 | 792.96 | 29.01 | 27.64 | 27.35 | 25.22 |
| 1,024 | BA | 899.38 | 1089.84 | 29.10 | 34.98 | 34.62 | 31.40 |
| 2,048 | AB | 965.53 | 744.77 | 29.63 | 27.62 | 27.48 | 24.49 |
| 2,048 | BA | 844.32 | 810.65 | 28.64 | 30.41 | 30.20 | 26.93 |

Mean decode changed by +7.8% at 1,024 tokens and −0.4% at 2,048.
Worst paired prefill and decode changes were −22.9% and −6.8%.
The file cache was purged and other apps closed between the two
1,024-token pairs. Output bytes and logit fingerprints matched at
both lengths.

A 40% confidence cutoff alone raised acceptance from 70.2% to 79.8%.
For roughly 1,024 outputs the target evaluated 1,161 rows instead
of 1,266, but needed 478 passes instead of 457. Pooled throughput
rose from 29.27 to 30.10 tokens/s and fell in one order.

### Verification over longer generations

In the earlier 2,048-token B runs, throughput was already 28.98
tokens/s in the first half and 29.05 in the second. The extra
confidence counters took 0.186 ms across 933 proposals.

To compare the same positions, the CLI alternated paths every 16
output positions at pass boundaries and reversed assignments in
the next launch. Rates pool tokens and elapsed seconds. Wins count
faster 128-token intervals after pooling.

- **First kernels** compares the same builds as the previous section.
- **Head, FP8 and drafts** adds the changes below to the first revision.
  The Rust runs preceded specialization of widths seven and eight.
  Each 4,096-token run had one eight-row pass and no seven-row passes.
- **Decode attention** isolates the subsequent cache-read change.
- **All decode changes** compares the complete decoder to the first
  revision. The separate gains cannot be added.

| Revision | Input | Output | Before t/s | After t/s | Gain | Wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| First kernels | Rust | 2,048 | 33.48 | 35.41 | +5.7% | 16/16 |
| First kernels | Rust | 4,096 | 28.90 | 30.76 | +6.4% | 32/32 |
| Head, FP8 and drafts | Rust | 2,048 | 30.55 | 32.73 | +7.1% | 16/16 |
| Head, FP8 and drafts | Rust | 4,096 | 29.28 | 31.20 | +6.6% | 31/32 |
| Head, FP8 and drafts | Python | 2,048 | 54.49 | 57.86 | +6.2% | 16/16 |
| Decode attention | Rust | 4,096 | 34.18 | 34.86 | +2.0% | 29/32 |
| All decode changes | Rust | 4,096 | 30.71 | 33.20 | +8.1% | 31/32 |

The first revision gained 5.3% then 6.2% in the two halves of the
2,048-token comparison. Over 4,096 tokens, the complete decoder gained
8.9% then 7.5% against that revision. Target GPU time fell from 24.73
to 22.69 ms/token, draft GPU time from 4.52 to 4.07 and expert read
wait from 3.15 to 3.10.

The first revision still slowed from 31.92 to 29.41 tokens/s between
the first and last quarters. Tokens per pass fell from 2.23 to 1.88.
Expert reads fell from 79.6 to 38.0 MB/token and the wait from 4.17
to 2.39 ms/token. Of the extra 2.68 ms/token, 2.09 came from the mix
and frequency of passes and 1.83 from GPU cost at the same widths.
Time outside GPU execution fell by 1.24 ms/token. Each change is
weighted by the mean of the two quarters' values for the other factor.
A fixed Metal computation also varied. The measurements cannot isolate
frequency, temperature, power policy or competing work.

### Output head, draft selection and attention

- **Q6_K.** Each fresh load rearranges four blocks into an 840-byte
  tile in place. A SIMD lane reads 32 consecutive six-bit codes.
  All codes and scales keep their precision. The resident head stays
  packed until eviction. Normal operation holds one layout. Switched
  trials charged both layouts to the same budget.
- **FP8.** Fixed kernels cover three through eight input rows and
  compute two output channels per SIMD group. A 16-row verification
  uses two eight-row tiles.
- **Drafts.** With exact routing, no route trace, a Q6_K head and
  DSpark confidence scores, the engine previews unfiltered stochastic
  draws on a copy of the sampler. It stops a greedy prefix below 40%
  predicted survival. A different draw can be the last candidate if
  its probability times the preceding prefix confidence reaches 15%.
  Later Markov scores assume the original token. Joint probability must
  cover the fraction of target time spent waiting on expert reads.
  At 40% wait or above, only matching draws qualify. Only the target
  advances the live sampler. The thresholds were selected on Rust.
- **Attention.** Decode selects the storage format before the inner
  loops, including pairs that span the window boundary. During prefill,
  a GPU lane reads eight adjacent values sharing one packed scale.
  Uniform 32-row tiles use one format. Mixed and partial tiles check
  each row.

### Standalone verification runs

These separate 69,000-token launches compare the first kernel
revision with the complete build on IQ1_M. Rust and ICQ used two
launches per build in opposite orders. Python used four. ICQ ended
after 376 tokens. Python copied many exact context matches.

| Task and output | Budget GiB | Prefill t/s | Decode t/s | Decode change | Worst prefill | Worst decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rust 4,096 | 80 | 915.5 → 1007.2 | 30.28 → 32.93 | +8.8% | -5.3% | +2.6% |
| Rust 2,048 | 80 | 897.2 → 916.2 | 30.68 → 32.69 | +6.5% | +2.1% | +5.0% |
| Python 2,048 | 80 | 887.0 → 910.4 | 49.82 → 55.29 | +11.0% | -3.4% | +6.7% |
| ICQ 376 | 80 | 854.9 → 878.2 | 27.35 → 30.71 | +12.3% | +2.2% | +10.7% |

The two 4,096-token runs reached 35.13 and 30.73 tokens/s. The first
1,024 positions averaged 36.02 and the last 1,024 averaged 29.90.
DSpark acceptance excluding lookup rose from 69.8% to 76.2%. The
revised hit rate was 98.55% including prefetches. GPU time fell from
29.78 to 27.03 ms/token overall. In the last quarter GPU execution
alone took 29.41 and 31.11 ms/token. Sustaining 35 tokens/s allows
28.57 ms/token in total.

The first two Python pairs averaged 0.7% lower prefill throughput.
Replaying both attention kernels twice per tile in alternating order
showed a 19.0% GPU time reduction and 200 wins over 205 real 512-query
tiles. Tile outputs matched byte for byte. The table excludes replays.

All requests matched output bytes and fingerprints of the last prefill
and committed target logits. Before the attention change, two prefill
audits counted 23,852 dispatches each. In the more divergent pair,
GPU time differed by over 20 seconds before the only changed grid.

## Setup

The [16-inch MacBook Pro](https://support.apple.com/en-us/126319)
(`Mac17,6`, non-touch Liquid Retina XDR) had an M5 Max, 18 CPU cores,
40 GPU cores and 128 GiB of unified memory. The standalone release
server ran on loopback under macOS 27.2.1.

Use DeepSeek V4.1 Flash-1214 with native MXFP4 experts and
**reasoning effort 75**. For [Chat Completions](../server.md#first-request), send
`"reasoning_effort": "high"` as a request field. Eremite’s
[V4.1 renderer](../../server/src/chat/deepseek.rs) inserts the numeric
effort once, before the first user message, following
[DeepSeek’s encoder](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/encoding/encoding.py).
The effort line ends in two newlines. Leave the prompt text unchanged
and supply no extra system message. Use a 1,048,576-token context.

## Prompt selection

Use one Rust implementation task and two unmodified prompts from
[NVIDIA SPEED-Bench v1.1](https://huggingface.co/datasets/nvidia/SPEED-Bench).
Eremite uses its own timing method for all three tasks. These rates
are separate from NVIDIA’s benchmark scores.

| Order | Task | Source |
| ---: | --- | --- |
| 1 | Implement copy-on-write KV pages in Rust | [Eremite source](#long-rust-tasks) |
| 2 | Explain ICQ’s role in instant messaging from supplied passages | `qualitative` question `ddc4b91449a847c2bb855a38dc2a1433` |
| 3 | Fill and explain 56 missing lines in a Python quantization module using repository context | `throughput_8k` question `2024e308d7985e7e9ff0e664ec445824` |

The 8K label describes an input bucket. Record the actual token count
after each model applies its chat template. Send each case as a single
user message without tools. The harness does not execute generated code.

### Long Rust tasks

The comparison used the 35,838-byte copy-on-write task. The lookup
task is an alternative for future runs. Keep identical prompt bytes
across budgets, modes and models.

Prepare the prompt in memory from one checkout. Keep the signatures,
comments, helpers and tests. Replace only the listed bodies with
`todo!()` on its own indented line. Start with the instruction below,
then a blank line. Prefix each file with `// ` and its repository-relative
path on one line. Preserve the final newline and separate files with a
blank line. Record the exact inputs used for each comparison.

**Copy-on-write KV pages** uses [kv_pages.rs](../../core/src/engine/kv_pages.rs).
Remove the bodies of `kv_page_table_needs_sync`, `kv_page_table_prepare_write`,
`kv_page_table_reset_writable`, `kv_page_table_fork` and
`kv_page_table_fork_delta_bytes`.

> Complete the five missing Rust functions in the KV page table. Share full prefix pages, copy a partial tail, and detach shared pages before writes. Handle reset and allocation failure without leaking pages or losing valid data. Account for the extra memory needed to fork. Return only the five complete functions in source order. Preserve the signatures and existing safety contracts.

**Speculative lookup and rejection** uses [lookup.rs](../../core/src/engine/lookup.rs)
followed by [draft_choice.rs](../../core/src/engine/draft_choice.rs).
Remove the bodies of `ContextLookup::{append, lookup_match, propose, propose_for_pass, record_verification}`
and `LookupWindow::{limit, record}`.

> Complete the seven missing Rust methods across these two modules. Maintain both suffix indexes, bound the search, and never match across a media marker. Prefer the longest match, then the longest continuation, then the most recent source. Grow the verification window on an uninterrupted match and reset it after rejection. Return the seven complete methods in source order and two regression tests for a rejected continuation and a media boundary. Keep the public API unchanged.

## Method

Use one fresh server per model, [budget](../server.md#memory) and mode.
Send requests one at a time in [prompt order](#prompt-selection).
Start with Rust and an empty expert cache. The next two requests can
reuse experts. Record cached prompt tokens separately. There was no
warmup. Testing started at 80 GiB. A file cache purge preceded
each original 100 GiB server start and the plain Python repeat.

| Mode | `draft` | `lookup` |
| --- | ---: | --- |
| Plain | 0 | `"off"` |
| Draft only | 5 | `"off"` |
| Draft and lookup | 5 | 15 |

Run DeepSeek in table order at 100 GiB and reverse order at 80 GiB.
Both budgets used a 2 GiB system reserve with disk state off. Server
overhead can put the process footprint above the model budget.

For this comparison, we repeated requests whose median model memory
during decode fell more than 0.06 GiB below budget. At 100 GiB this
affected plain Python and all three requests with draft and lookup.
We replayed Rust and ICQ before plain Python to preserve cache reuse
and kept their original plain timings.

Send one streaming Chat Completions request at a time with usage
reporting. Set temperature and top-p to 1, top-k to 0 and seed to 42.
Leave min-p and presence penalty at 0 and repetition penalty at 1.
Stop at the model’s natural end or 4,096 generated tokens,
including reasoning. Report the actual length, reasoning count and
stop reason. An answer can finish early or reach the cap during reasoning.

These runs used the change in `totals.prefilled_tokens` and
`totals.prefill_seconds` between idle samples bracketing each request.
Decode time came from the worker’s prefill completion and generation end
messages, timed to 1 ms. For new runs use the same
[timing boundaries](../server.md#throughput) directly from `timing`.

For each request, take the changes in the `speculation` counters from
`/v1/status`. Pair `draft_accepted` with `draft_offered` and
`lookup_accepted` with `lookup_offered`. A single verification pass
can check several tokens. If a source offers no tokens, its acceptance
rate is undefined.

### Five-second samples

The December 18 runs polled status about twice a second. For each
decode sample, take the nearest earlier sample at least five seconds
back in the same request. Discard intervals longer than 5.7 seconds.
Divide the increase in generated tokens by the actual elapsed time
between the midpoints of the two polls. Keep the highest rate.
The sampled intervals omit the edges of the decode, so a short reply
can have a sampled high below its full-request mean.

## Correctness and limits

For each prompt, the generated token count, finish reason and separate
SHA-256 hashes of streamed reasoning and answer bytes matched across
modes and budgets. The programming tasks produced no final answers, so
these results cannot establish code quality. Each row reports one
request, which limits conclusions about repeatability.

For these runs, we checked the total accepted tokens and verification
passes across both sources against the worker’s summary for each request.

The [packed verification check](../../.agents/skills/eremite-checks/SKILL.md#checkpoints)
compares serial and verified logits and cache state after acceptance
or rejection. Recomputing a generated continuation by prefill can
round differently from retaining its incremental decode state.
