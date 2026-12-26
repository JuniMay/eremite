# Eremite

Run large language and multimodal models locally on Apple silicon, with a
Mac app and an OpenAI-compatible API for clients including Codex.
**Elastic memory** lets you run models larger than RAM. Eremite loads
the groups of weights each token needs (experts) from SSD, caches them
in available RAM and gives space back as other apps need it.

## Performance

We tested **DeepSeek V4.1 Flash-1214** with native MXFP4 experts and
**reasoning effort 75** on December 18, 2026. The 16-inch MacBook Pro
had an M5 Max, 40 GPU cores, 128 GiB of unified memory and a non-touch
Liquid Retina XDR display.

The [memory budget](docs/server.md#memory) caps model weights, cached
experts, temporary buffers and session state together. Eremite may use
less when other apps need RAM. On the Rust task, the server process
including the model peaked at about
**101–102 GiB** with a 100 GiB budget and **81–82 GiB** with an 80 GiB
budget, depending on the decoding mode.

Prefill measures prompt processing. **Decode mean** covers all generated
tokens in one request, including reasoning.
**5 s high** is the fastest [sampled decode interval](docs/performance/deepseek-v4.1-flash.md#five-second-samples)
of about five seconds. Plain generates one token at a time. Draft proposes
up to five tokens for verification. Lookup can also propose up to
15 tokens copied from earlier context.

**100 GiB model budget**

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

**80 GiB model budget**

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

The Rust task uses Eremite’s key/value (KV) cache code. The other two
prompts come from [NVIDIA SPEED-Bench](https://huggingface.co/datasets/nvidia/SPEED-Bench).
Eremite timed each request with its own harness. Both programming prompts
hit the 4,096-token limit during reasoning. Only the ICQ question produced
a final answer. See [measurements and settings](docs/performance/deepseek-v4.1-flash.md).

## Quick start

Use an Apple silicon Mac with macOS 27, Xcode 27, stable Rust via rustup
and Python 3. Install the native libraries with Homebrew, then build and
open the app from the repository root.

```sh
brew install pkgconf jpeg-turbo webp
make bundle
open build/eremite.app
```

1. In **Library**, check the download size and fetch a model's required parts.
2. Open the gear at bottom left. Under **Models**, turn on **Serve on restart**
   for that model and click **Save**.
3. Return to Overview and click **Start server**. Check the default address with
   `curl -fsS http://127.0.0.1:8000/health`.

The app creates its settings and API key under `~/.eremite` on first
launch. The health check is public. For inference, use the
[authenticated request example](docs/server.md#first-request) or
[connect Codex](docs/codex.md#setup).

The bundle is signed locally and uses Homebrew libraries on the build Mac.
Closing the window leaves the app running in the menu bar. Quitting stops
the server.

For the standalone CLI, run `make cli` and then `build/eremite --help`.
Use `build/eremite -m "$MODEL" -p "Hello"` with `MODEL` set to a local
checkpoint directory.

For DeepSeek V4.1 Flash-1214 you can use local Unsloth `UD-IQ1_M` or
`UD-Q2_K_XL` [GGUF experts](docs/server.md#deepseek-gguf-experts).
Keep the native checkpoint and set `GGUF` to the first shard. See the
[64 GiB and 80 GiB comparison](docs/performance/deepseek-v4.1-flash.md#gguf-at-64-gib-versus-80-gib)
for speed, expert reads and verification.

```sh
build/eremite -m "$MODEL" --experts "$GGUF" -p "Hello"
```

## Supported models

| Model | Input | Output |
| --- | --- | --- |
| DeepSeek V4.1 Flash | Text, images | Text |
| Qwen4-35B-A3B ([FP8 or NVFP4](docs/server.md#qwen4-checkpoints)) | Text, images, video | Text |
| Liquid d1 | Text, images | Decisions and scores |
| MiniMax-H3-Image | Text, images | Images |
| MiniMax-H3 Video | Text, reference media | Video with audio |
| Nemotron-3.5-Transcribe | Audio | Transcripts and English translations |

The [Library catalog](scripts/models.json) lists downloads. Its DeepSeek
entry uses Flash-1017. To run Flash-1214 or another local checkpoint,
[configure its directory](docs/server.md#settings).

## Documentation

- [Desktop app](docs/app.md) and [server API](docs/server.md)
- [GPUI component library and gallery](ui/gpui/README.md)
- [Codex setup](docs/codex.md) and [media skills](skills/README.md)
- Performance guides for [DeepSeek](docs/performance/deepseek-v4.1-flash.md) and [Qwen4](docs/performance/qwen4-35b-a3b.md)
- [Build and test](.agents/skills/eremite-checks/SKILL.md) and [troubleshooting](.agents/skills/eremite-troubleshooting/SKILL.md)

## Credits

Inspired by antirez's [ds4](https://github.com/antirez/ds4). Models and
components by [DeepSeek](https://huggingface.co/deepseek-ai),
[Qwen](https://huggingface.co/Qwen), [Liquid AI](https://www.liquid.ai)
(including its reranking prompt), [MiniMax](https://huggingface.co/MiniMaxAI),
[Comfy-Org](https://huggingface.co/Comfy-Org),
[NVIDIA](https://huggingface.co/nvidia) and [Unsloth](https://huggingface.co/unsloth).

Eremite uses [deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe)
for chat formatting, [SearXNG](https://github.com/searxng/searxng) for
search, and the GGUF format and quantization codebooks from
[llama.cpp](https://github.com/ggml-org/llama.cpp)
([MIT notice](core/kernels/gguf_grids.metal)).
