# Eremite

Run large language and multimodal models locally on Apple silicon, with a
Mac app and an OpenAI-compatible API for clients including Codex.
**Elastic memory** lets you run models larger than RAM. Eremite loads
the groups of weights each token needs (experts) from SSD, caches them
in available RAM and gives space back as other apps need it.

## Performance

**DeepSeek V4.1 Flash-1214** with native MXFP4 experts and **reasoning effort 75**
on a 16-inch MacBook Pro (M5 Max, 40 GPU cores, 128 GiB of
unified memory, non-touch Liquid Retina XDR). The [memory budget](docs/server.md#memory)
caps model weights, cached experts, workspace and session state together.
The server process can use more.

Each cell shows prompt processing (prefill) / **average generation speed**
(decode) / fastest sampled decode interval, in tokens/s. Intervals last
about 40 seconds. A dash means too few samples.

Plain generates one token at a time. Draft proposes up to five tokens
for the model to verify. Lookup can also propose up to 15 tokens copied
from earlier context.

| Workload | Budget | Plain | Draft 5 | Draft 5 + lookup 15 |
| --- | ---: | ---: | ---: | ---: |
| Rust KV page implementation | 100 GiB | 392.41 / **19.91** / 21.3 | 382.37 / **20.03** / 20.7 | 385.71 / **20.68** / 21.3 |
| Rust KV page implementation | 80 GiB | 320.09 / **17.19** / 17.7 | 359.73 / **17.84** / 18.6 | 367.81 / **18.26** / 19.1 |
| ICQ passage question | 100 GiB | 72.82 / **14.86** / — | 70.33 / **16.09** / — | 70.91 / **16.57** / — |
| ICQ passage question | 80 GiB | 62.68 / **12.25** / — | 62.02 / **11.94** / — | 62.11 / **13.85** / — |
| Python quantization module | 100 GiB | 448.51 / **17.61** / 18.4 | 382.39 / **20.89** / 21.7 | 429.54 / **19.65** / 20.2 |
| Python quantization module | 80 GiB | 349.19 / **14.98** / 16.3 | 334.03 / **16.76** / 18.2 | 383.35 / **16.81** / 17.4 |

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
2. In **Settings → Models**, enable **Serve** for that model.
3. Click **Start server**. Check the default address with
   `curl -fsS http://127.0.0.1:8000/health`.

The app creates its settings and API key under `~/.eremite` on first
launch. The health check is public. For inference, use the
[authenticated request example](docs/server.md#first-request) or
[connect Codex](docs/codex.md#setup).

The bundle is signed locally and uses Homebrew libraries on the build Mac.
Closing the window leaves the app running in the menu bar. Quitting stops
the server.

## Supported models

| Model | Input | Output |
| --- | --- | --- |
| DeepSeek V4.1 Flash | Text, images | Text |
| Inkling-2-Mini | Text, images | Text |
| Qwen4-35B-A3B | Text, images, video | Text |
| Liquid d1 | Text, images | Decisions and scores |
| MiniMax-H3-Image | Text, images | Images |
| MiniMax-H3 Video | Text, reference media | Video with audio |
| Nemotron-3.5-Transcribe | Audio | Transcripts and English translations |

The [Library catalog](scripts/models.json) lists downloads. Its DeepSeek
entry uses Flash-1017. To run Flash-1214 or another local checkpoint,
[configure its directory](docs/server.md#settings).

## Documentation

- [Desktop app](docs/app.md) and [server API](docs/server.md)
- [Codex setup](docs/codex.md) and [media skills](skills/README.md)
- Performance guides for [DeepSeek](docs/performance/deepseek-v4.1-flash.md) and [Qwen4](docs/performance/qwen4-35b-a3b.md)
- [Build and test](.agents/skills/eremite-checks/SKILL.md) and [troubleshooting](.agents/skills/eremite-troubleshooting/SKILL.md)

## Credits

Inspired by antirez's [ds4](https://github.com/antirez/ds4). Models and
components by [DeepSeek](https://huggingface.co/deepseek-ai),
[Thinking Machines Lab](https://huggingface.co/thinkingmachines),
[Qwen](https://huggingface.co/Qwen), [Liquid AI](https://www.liquid.ai)
(including its reranking prompt), [MiniMax](https://huggingface.co/MiniMaxAI),
[Comfy-Org](https://huggingface.co/Comfy-Org),
[NVIDIA](https://huggingface.co/nvidia) and [Unsloth](https://huggingface.co/unsloth).

Eremite uses [deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe)
for chat formatting, [SearXNG](https://github.com/searxng/searxng) for
search, and the GGUF format and quantization codebooks from
[llama.cpp](https://github.com/ggml-org/llama.cpp)
([MIT notice](core/kernels/gguf_grids.metal)).
