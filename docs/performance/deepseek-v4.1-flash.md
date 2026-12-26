# DeepSeek V4.1 Flash performance

For quantized weights, see [GGUF expert overrides](#gguf-expert-overrides-at-80-gib)
and [the 64 GiB and 80 GiB comparison](#gguf-at-64-gib-versus-80-gib).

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
also gave mixed results. The default kernels remain unchanged.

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
