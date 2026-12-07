# ovtool — A Comprehensive OpenVINO Command-Line Tool

A multi-purpose inference CLI built on [OpenVINO GenAI](https://github.com/openvinotoolkit/openvino.genai), supporting:

- **LLM inference**: one-shot generation + interactive multi-turn chat, streaming output, full sampling controls
- **OpenAI-compatible API server**: expose a converted LLM behind `POST /v1/chat/completions` (incl. SSE streaming), `POST /v1/completions` and `GET /v1/models`
- **Browser WebUI**: pick any converted model, load it on a device and chat / generate images from the browser (`ovtool webui`)
- **Multimodal (VLM) inference**: image + text Q&A (converted LLaVA / Qwen-VL / Qwen2-VL / Ministral-3 / MiniCPM-V / InternVL models)
- **Text-to-speech (TTS)**: SpeechT5, Kokoro-82M and Qwen3-TTS CustomVoice synthesis to WAV, with speaker/voice selection, language and speed controls
- **Speech recognition (ASR)**: Whisper, Qwen3-ASR and SenseVoiceSmall transcription of any WAV (`ovtool asr` — auto downmix/resample, language forcing, `--task translate`, segment timestamps, `--itn` punctuation)
- **Embeddings & reranking**: text vectorization (query/document modes, cosine retrieval ranking) and cross-encoder reranking for RAG pipelines
- **Image generation**: Text2Image and Image2Image with the SD / SDXL / Flux families
- **Device selection & runtime options**: CPU / GPU / NPU / AUTO / HETERO, with pass-through OpenVINO runtime properties
- **Model conversion & quantization**: one-command export of Hugging Face models to OpenVINO IR with INT8 / INT4 weight compression (AWQ supported)

## Setup

```bash
# from PyPI (published as https://pypi.org/project/ovtool/)
pip install ovtool

# or from a checkout, editable:
conda create -n openvino-cli python=3.13 -y -c conda-forge --override-channels
conda activate openvino-cli
pip install -e .            # inference deps (openvino / openvino-genai / openvino-tokenizers)
pip install "optimum-intel[openvino]" onnx   # conversion/quantization deps (or pip install -e ".[convert]")
```

After installation the command entry point is `ovtool` (equivalent to `python -m ovtool.cli`).

## Testing

```bash
pip install -e ".[test]"
pytest
```

The suite (~210 tests) exercises ovtool's own logic — registry gating, RAG
chunking / storage / retrieval (with a stub embedder), text extraction,
quant-config building, CLI wiring and the webui/serve handler plumbing — so
it needs **no models and no GPU/NPU**. CI runs it on every push and pull
request for Python 3.10 and 3.11 (`.github/workflows/ci.yml`); conversions
that need `optimum-intel` are skipped automatically when the extra is absent.

## Docker

A runtime image (~700MB, **no model weights, no torch/convert extras**) is published to GHCR:

```bash
docker pull ghcr.io/dunegym/ovtool:latest

# models and the HF download cache live in volumes, never in the image
docker volume create ovtool-models
docker run --rm -v ovtool-models:/models ghcr.io/dunegym/ovtool devices

# pull a pre-converted model from the models repo, then run
docker run --rm -v ovtool-models:/models -v ovtool-cache:/cache \
    ghcr.io/dunegym/ovtool download dunegym/openvino-models \
    --subfolder llm/Qwen3-0.6B/int4-sym-g128 -o /models/llm/Qwen3-0.6B/int4-sym-g128
docker run --rm -v ovtool-models:/models \
    ghcr.io/dunegym/ovtool generate -m /models/llm/Qwen3-0.6B/int4-sym-g128 -d CPU "hello"

# webui / serve inside a container must bind 0.0.0.0 to be reachable.
# the webui can read/write local paths (KB ingestion, downloads, image
# output) — behind 0.0.0.0 always pass --api-key and keep the port private
docker run -p 7860:7860 -v ovtool-models:/models \
    ghcr.io/dunegym/ovtool webui --host 0.0.0.0 --api-key <secret> --models-dir /models
```

Notes: CPU inference works out of the box (verified ~58 tok/s on Qwen3-0.6B);
GPU/NPU need device passthrough (e.g. `--device /dev/dri` + driver stack).
Conversion/quantization is a host-side concern — the image only runs inference.
Build locally with `docker build -t ovtool .` (`.dockerignore` excludes all
weights). Publishing is automated by `.github/workflows/docker-publish.yml`
on `v*` tags. Git-Bash/MSYS users: prefix docker commands with
`MSYS_NO_PATHCONV=1` so `/models` style arguments are not rewritten.

## Quick Start

```bash
# 1. List available inference devices
ovtool devices

# 2. Convert + INT4-quantize an LLM (downloaded from Hugging Face)
ovtool convert llm Qwen/Qwen3-0.6B -o ./qwen3-06b-int4

# 3. One-shot generation
ovtool generate -m ./qwen3-06b-int4 -d CPU "Describe OpenVINO in one sentence"

# 4. Interactive multi-turn chat
ovtool chat -m ./qwen3-06b-int4 -d GPU --opt perf_mode=LOW_LATENCY
```

## Subcommand Reference

### `ovtool models [remote|local] [query]`

**`remote`** (default) lists the built-in compatibility registry — HF models with
their verified (device × quantization × parameter) combinations — marking which
variants are available locally (`*`), without the convert command examples:

- asymmetric INT4 LLMs on NPU (symmetric INT4 required)
- diffusion or VLM pipelines on NPU (unsupported/hang in testing)
- image inputs for the 0.8B–2B Qwen3-VL / Qwen3.5 models on the current openvino-genai release
- `--max-new-tokens` exceeding the NPU static response budget (warning)

**`local`** lists every model found on disk with its path and size.

Local discovery scans `./models` plus **every root listed in the
`OVTOOL_MODELS_PATH` environment variable** (path-separator separated, e.g.
`OVTOOL_MODELS_PATH=D:\ovmodels;E:\more`), recursively: any directory
containing exported OpenVINO artifacts (`openvino_model.xml` /
`openvino_language_model.xml` / `model_index.json`) is auto-classified as
llm / vlm / image. The web UI catalog (`ovtool webui`) picks up the same
roots and additionally offers an **add-path box** in the sidebar: type any
directory, click `+`, and its models (found recursively) join the
category → model → quantization cascade for the session. Both the box and the
other UI preferences (dark/light theme, English/中文 language) live behind the
⚙ button in the top-right corner; enabling *Persist paths across restarts*
saves the whole panel — theme, language, extra roots and the UI state
(model/device selections and generation parameters, synced as you
change them) — to `~/.ovtool/webui_settings.json` so everything
survives restarts; disabling it removes the file and the next start
falls back to defaults.

### `ovtool devices`

Lists available OpenVINO devices with full device names, driver versions, and sub-devices (e.g. `GPU.0 / GPU.1`).

### `ovtool convert <kind> <model>`

| kind | Model family | Default export task |
|---|---|---|
| `llm` | Text LLMs | `text-generation-with-past` |
| `vlm` | Vision-language models | `image-text-to-text` |
| `image` | Diffusion image generation | Auto-selected per model (SD / SDXL / Flux / LCM) |
| `tts` | Text-to-speech (SpeechT5 / Kokoro / Qwen3-TTS) | `text-to-audio` (defaults to fp16 — small, quantization-sensitive models) |
| `asr` | Speech recognition (Whisper / Qwen3-ASR / SenseVoiceSmall) | `automatic-speech-recognition` (defaults to fp16; the GenAI 2026.5 families go through optimum's own exporter) |
| `embed` | Text embedding models (BGE / GTE / E5 / MiniLM ...) | `feature-extraction` (defaults to fp16) |
| `rerank` | Cross-encoder rerankers (BGE-Reranker / ms-marco ...) | `text-classification` (defaults to fp16) |

Common options:

- `-o DIR` output directory (default `./<model-name>-<quant-format>`)
- `--weight-format`: presets such as `fp32` / `fp16` / `int8` / `int4` / `int4_symg128` (symmetric, group 128)
- `--sym` / `--asym`: symmetric / asymmetric quantization (**symmetric INT4 is required for NPU**; asymmetric gives better accuracy on CPU/GPU)
- `--ratio 0.8`, `--group-size 64`: INT4 compression ratio and group size
- `--awq --dataset wikitext2`: activation-aware weight quantization (AWQ)
- `--trust-remote-code`: allow custom modeling code from the HF repo

Examples:

```bash
ovtool convert vlm openbmb/MiniCPM-V-2_6 -m ./minicpmv-int4 --sym
ovtool convert image stabilityai/sd-turbo -m ./sd-turbo-ir --weight-format int8
ovtool convert tts microsoft/speecht5_tts -o ./speecht5-fp16
ovtool convert tts hexgrad/Kokoro-82M --trust-remote-code -o ./kokoro
ovtool convert asr openai/whisper-large-v3-turbo --weight-format int8 -o ./whisper-large-v3-turbo-int8
ovtool convert llm ibm-granite/granite-4.0-micro -o ./granite-4.0-micro-awq --weight-format int4 --awq
```

TTS notes: the SpeechT5 export automatically pulls the `speecht5_hifigan`
vocoder (override with `--vocoder`); Kokoro needs `pip install kokoro` at
export time (it also fetches misaki G2P data, incl. a spacy model, from the
network) plus `--trust-remote-code`, and copies its 54 `voices/*.bin` packs
into the output directory.

### `ovtool download`

Downloads a Hugging Face repo — or a single subfolder of it — to a local
directory, with a choice of **endpoint**: `huggingface.co` (default) or
`hf-mirror.com` (mirror for blocked networks), plus an optional `--proxy`:

```bash
# a whole repo
ovtool download Qwen/Qwen3-0.6B -o ./qwen3

# one quantization variant out of a multi-model repo
ovtool download dunegym/openvino-models \
    --subfolder llm/Qwen3-0.6B/int4-sym-g128 -o ./qwen3-sym

# via the mirror endpoint
ovtool download Qwen/Qwen3-0.6B --endpoint hf-mirror.com -o ./qwen3
```

Downloads resume per file (huggingface_hub cache) and print per-file
progress. The web UI offers the same feature in its settings panel: repo id,
optional subfolder, destination, endpoint and proxy, with a live progress
line — and the downloaded directory is added to the model catalog
automatically when it contains OpenVINO models.

### `ovtool generate` / `ovtool chat` (LLM)

Shared options: `-m` model directory; `-d` device (`CPU`/`GPU`/`NPU`/`AUTO`/`HETERO:GPU,CPU`…);
`--opt KEY=VALUE` runtime options (repeatable), e.g.:

- `--opt perf_mode=THROUGHPUT|LOW_LATENCY|CUMULATIVE_THROUGHPUT`
- `--opt inference_num_threads=8`
- `--opt num_streams=auto`

Generation parameters: `--max-new-tokens`, `--temperature` (>0 enables sampling), `--top-p`, `--top-k`,
`--repetition-penalty`, `--rng-seed`, `--stop-tokens`; `--no-stream` disables streaming; `--stats` prints TTFT/TPOT/throughput.

**NPU-specific options** (defaults applied automatically with `-d NPU`): `--max-prompt-len` (default 16384) and
`--min-response-len` (default 256) set the static-shape compile budget. NPU models must be converted with
`ovtool convert llm ... --weight-format int4 --sym` (symmetric quantization).

Chat-mode built-in commands: `/exit` to quit, `/reset` to clear history, `/system <text>` to set the system prompt.

### `ovtool serve` (OpenAI-compatible API)

Serves a converted LLM behind an OpenAI-format HTTP API, so any OpenAI client
library / tool can use it directly:

```bash
ovtool serve -m ./qwen3-06b-int4 -d GPU --port 8000
```

| Endpoint | Notes |
|---|---|
| `POST /v1/chat/completions` | `messages` / `stream` (SSE) / `temperature` / `top_p` / `top_k` / `max_tokens` (also `max_completion_tokens`) / `stop` / `seed` / `n` (≤8) / `stream_options.include_usage` |
| `POST /v1/completions` | legacy text completions, same sampling params |
| `GET /v1/models`, `GET /health` | served-model listing / liveness |

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="ovtool")
resp = client.chat.completions.create(
    model="any", messages=[{"role": "user", "content": "hello"}])
```

Implementation notes: the chat template is rendered per request via the
model's own tokenizer (`apply_chat_template`), so the server is stateless and
safe across clients; a single pipeline is shared and generation is serialized
with a lock. `usage` token counts come from GenAI perf metrics. Optional
`--api-key KEY` requires `Authorization: Bearer KEY` on every request.
Tools/function calling, `logprobs` and image content are rejected with a 400
(use `ovtool vlm` for multimodal).

### `ovtool webui` (Browser UI)

```bash
ovtool webui --port 7860 --models-dir ./models
# expose beyond localhost only with a key:
ovtool webui --host 0.0.0.0 --api-key secret --models-dir ./models
```

Opens a single-page UI (no build step, no CDN dependencies) over the models
directory (`<kind>/<model>/<variant>/` layout, same as the
[openvino-models](https://huggingface.co/dunegym/openvino-models) repo).
The web UI can read and write local paths (knowledge-base ingestion, image
output and download destinations), so it binds to 127.0.0.1 by default; with
`--api-key` every `/api/*` call requires `Authorization: Bearer <key>` (the
browser UI asks for the key once and stores it) — use it whenever `--host`
is not loopback. Tabs:

- **Chat tab** — pick an llm/vlm variant + device, Load, then multi-turn chat
  with SSE streaming, sampling params and token usage; VLM models can take
  image attachments (except the registry's text-only entries)
- **Image tab** — pick a diffusion variant, generate with prompt / size /
  steps / guidance / seed controls; segmented loading (`TE,DENOISE,VAE`, e.g.
  `NPU,NPU,GPU`) fixes static geometry at load time, mirroring `--devices`
- **Devices tab** — live OpenVINO device table

One pipeline is resident at a time (loading runs in a background thread, the
UI polls status); switching models unloads the previous one. Every load goes
through the compatibility registry, so known-bad combos (e.g. asymmetric INT4
on NPU) fail fast with the registry's guidance. Backend is stdlib-only,
reusing the serve implementation for chat templating.

### `ovtool vlm` (Multimodal)

```bash
ovtool vlm -m ./minicpmv-int4 -d GPU -i ./photo.jpg "Describe the contents of this image"
```

`-i` may be repeated to pass multiple images; generation parameters are the same as for LLMs.

### `ovtool tts` (Text-to-Speech)

```bash
# SpeechT5: English TTS with the built-in default speaker (cmu-arctic x-vector)
ovtool tts -m ./speecht5-fp16 -d CPU "Describe OpenVINO in one sentence" --out ./out.wav

# Kokoro: pick a voice from the model's voices/ pack (54 available)
ovtool tts -m ./kokoro --speaker af_heart --language en-us --speed 1.0 "Hello!"

# Qwen3-TTS CustomVoice (GenAI 2026.5+): voice by name, zh / en / ja / ko
ovtool convert tts Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice -o ./qwen3-tts-0.6b-customvoice-fp16
ovtool tts -m ./qwen3-tts-0.6b-customvoice-fp16 -d GPU --speaker Serena --language Chinese "你好！"
ovtool tts -m ./qwen3-tts-0.6b-customvoice-fp16 -d GPU --speaker Aiden --language English \
    --instruct "Speak slowly and softly" "Hello from ovtool."
```

Options: `--speaker <voice>` (Kokoro voice name, e.g. `af_heart` / `am_michael`,
default: first pack, all names listed on first run; Qwen3-TTS built-in speaker
name — `Vivian`, `Serena`, `Uncle_Fu`, `Dylan`, `Eric`, `Ryan`, `Aiden`,
`Ono_Anna`, `Sohee`), `--speaker-embedding FILE`
(explicit `.bin` override — for SpeechT5 a 512-float x-vector), `--language`
(Kokoro G2P: `en-us` / `en-gb` end-to-end; `es` / `fr-fr` / `hi` / `it` / `pt-br`
require espeak-ng; Qwen3-TTS: English language name such as `Chinese`),
`--instruct TEXT` (Qwen3-TTS delivery style), `--speed` (Kokoro),
`--minlenratio` / `--maxlenratio` /
`--threshold` (SpeechT5 stop-behavior), `--stats`, `--out FILE` / `--out-dir`.
Backend-specific parameters passed to the wrong backend are ignored with a
warning. Output is 16-bit PCM mono WAV at the model's native rate
(SpeechT5 16 kHz, Kokoro 24 kHz, Qwen3-TTS 24 kHz). **CPU is considerably faster than GPU for SpeechT5 / Kokoro**
(verified ~10x: these are small autoregressive models where per-step iGPU
overhead dominates). NPU is rejected by the registry (not supported upstream).

### `ovtool asr` (Speech Recognition)

```bash
ovtool convert asr openai/whisper-small -o ./whisper-small-fp16   # fp16 by default

# any WAV works: mono/stereo, any sample rate, 16-bit PCM or 32-bit float
# (auto downmixed and resampled to the 16 kHz mono the model expects)
ovtool asr -m ./whisper-small-fp16 -d CPU recording.wav
ovtool asr -m ./whisper-small-fp16 -d GPU zh.wav --language zh --timestamps
ovtool asr -m ./whisper-small-fp16 -d CPU jp.wav --task translate   # -> English

# the same command runs the larger Whisper tiers and the GenAI 2026.5 families
ovtool convert asr openai/whisper-large-v3-turbo --weight-format int8 -o ./whisper-large-v3-turbo-int8
ovtool asr -m ./whisper-large-v3-turbo-int8 -d GPU meeting.wav

ovtool convert asr FunAudioLLM/SenseVoiceSmall --trust-remote-code -o ./sensevoice-small-fp16
ovtool asr -m ./sensevoice-small-fp16 -d GPU zh.wav --language zh --itn     # zh/yue/en/ja/ko

ovtool convert asr Qwen/Qwen3-ASR-0.6B --trust-remote-code -o ./qwen3-asr-0.6b-fp16
ovtool asr -m ./qwen3-asr-0.6b-fp16 -d GPU meeting.wav                      # 30+ languages, auto-detected
```

Whisper models cover 99 languages (incl. zh); `.en` siblings are English-only
but convert the same way. `--language` takes a different form per family:
Whisper the code (`zh`), SenseVoiceSmall the code (`zh` / `yue` / `en` / `ja` /
`ko`), Qwen3-ASR the English language name (`zh` is mapped to `Chinese`).
`--task translate`, `--timestamps` and `--initial-prompt` are Whisper options
(on Qwen3-ASR `--initial-prompt` becomes the request context); `--itn` turns on
SenseVoiceSmall's punctuation and number normalization. `--stats` reports the
realtime factor. Qwen3-ASR / SenseVoiceSmall / Fun-ASR need GenAI 2026.5 and a
pinned export environment (known limitations #11).

### `ovtool embed` / `ovtool rerank` (Retrieval)

```bash
# convert (pooling config from sentence-transformers is preserved automatically)
ovtool convert embed BAAI/bge-small-en-v1.5 -o ./bge-small
ovtool convert rerank BAAI/bge-reranker-v2-m3 -o ./bge-reranker

# vectorize documents (prints dim / norm / preview; --json for full vectors)
ovtool embed -m ./bge-small "OpenVINO is a toolkit" "A cat video"

# retrieval ranking: cosine similarity of the query against every document
ovtool embed -m ./bge-small --query "what is OpenVINO?" \
    --query-instruction "Represent this sentence for searching relevant passages: " \
    "OpenVINO optimizes inference" "A cat video" "An inference toolkit from Intel"

# cross-encoder reranking (sigmoid relevance scores, sorted)
ovtool rerank -m ./bge-reranker "what is OpenVINO?" \
    "OpenVINO is an open-source inference toolkit" "A cat sits on the mat" \
    "OpenVINO 支持 CPU、GPU 和 NPU 推理加速"
```

`embed` options: `--query` (query-side embedding; with document texts it
becomes cosine ranking), `--pooling cls|mean|last_token` (default: auto from
the copied `1_Pooling/config.json`, else mean — GenAI does not auto-detect
pooling), `--no-normalize`, `--query-instruction` / `--embed-instruction`
(bge / e5 style prefixes), `--max-length`, `--batch-size`, `--json [--out FILE]`.
`rerank` options: `--top-n`, `--instruction` (Qwen3 reranking task),
`--json`. Both take `-d device` and `--opt`. BGE models work best with the
query instruction above; E5 models use `--query-instruction "query: "` /
`--embed-instruction "passage: "`.

**Qwen3 retrieval models**: `Qwen3-Embedding` converts via `convert embed`
(feature-extraction) — `ovtool embed` auto-applies its LAST_TOKEN pooling and
the official query instruction. `Qwen3-Reranker` converts via `convert llm`
(text-generation-with-past — the LLM export path, not `convert rerank`);
`ovtool rerank` detects the qwen3 model type and wraps query/documents in the
official yes/no instruction template automatically (GenAI feeds them to the
model verbatim, so without the template the scores are near-random).
`--instruction` customizes the reranking task text. Verified sizes: 0.6B and
4B (both in the [models repo](https://huggingface.co/dunegym/openvino-models),
each embedder fp16/int8 and reranker int4/int8).

**Multimodal (VL) embedders**: `Qwen/Qwen3-VL-Embedding-2B` runs through the
same `ovtool embed` command — `-i/--image` (repeatable) embeds images next to
texts and one `--query` ranks them together:

```bash
ovtool embed -m models/embed/Qwen3-VL-Embedding-2B/fp16 \
    --query "a dog surfing on a wave" \
    "a cat sitting on furniture indoors" \
    -i beach_dog.png -i sofa_cat.jpg
```

The export currently needs a pinned optimum-intel commit (see known
limitations #7/#8); `Qwen3-VL-Reranker` has no GenAI pipeline yet (#7).

### `ovtool image` / `ovtool image2image` (Diffusion)

```bash
ovtool image -m ./sd-turbo-ir -d GPU "a corgi surfing a wave" \
    --width 512 --height 512 --steps 8 --guidance-scale 1.0 --seed 42 \
    --out-dir ./generated
```

Options: `--width/--height`, `--steps` (denoising steps), `--guidance-scale`, `--num-images`,
`--negative-prompt`, `--seed`, `--scheduler` (e.g. `LCM`, `EULER_ANCESTRAL`, depending on the model), `--out-dir`.

**Segmented multi-device execution** (`--devices TEXT,DENOISE,VAE`): each pipeline component
gets its own device, which is how diffusion runs on the NPU (VAE decode is not NPU-capable
and stays on GPU/CPU). Shapes are fixed statically to `--width/--height/--num-images`:

```bash
ovtool image -m ./sd-turbo-int8 -d GPU --devices NPU,NPU,GPU \
    "a corgi surfing a wave" --steps 4 --guidance-scale 1.0 --seed 42
```

Verified with sd-turbo int8 (512px, 4 steps): first run compiles the NPU graphs (~2 min,
cached under `<model>/cache`), subsequent runs ~12s — on par with an all-GPU run (~14s) at
near-identical output for the same seed. The registry blocks whole-pipeline `-d NPU` for
image models but allows the segmented form; putting the VAE on NPU triggers a warning.

**Full image-model audit (2026-09-29)**: all six models pass GPU generation in both
variants (int8 + int4-g64, 13-39s each) and **all six int8 variants pass segmented
NPU** (`--devices NPU,NPU,GPU` @ 512px): first-compile times SD-1.5 ~105s,
SD-3.5 ~10.6min, FLUX.2-klein ~12.7min (smaller models compile in ~1-3min); warm
cache loads are 11-21s. First compiles look like a hang (no progress output) —
let them finish; the blob cache under `<model>/cache` also resumes interrupted
compiles. int4-g64 on NPU remains blocked (Level0 compilation failure, registry
note).

> Note: diffusion models are officially recommended to run on **GPU** (which is also the default device).

## Device Selection Guide

| Device | Best for | Notes |
|---|---|---|
| CPU | General use, accelerated by AVX2/AVX-512/AMX | LLMs work with INT4/INT8 |
| GPU (iGPU / Arc / DC GPU) | Best for diffusion; good LLM throughput | Requires Intel graphics drivers |
| NPU (Core Ultra) | Low-power LLM inference; **text-mode VLM inference (Qwen3-VL int4-sym, verified)**; diffusion in segmented mode (`image --devices NPU,NPU,GPU`) | **Symmetric INT4 required for LLMs** (`convert ... --sym`); static-shape execution — LLM budget via `--max-prompt-len` (default 16384) / `--min-response-len` (default 256), measured ~21 tok/s on Qwen3-0.6B with the local NPU 3720 |
| AUTO / HETERO | Automatic selection / mixed execution | Useful when device capabilities are uncertain |

## Code Structure

```
ovtool/
├── cli.py          # Entry point & subcommand registration
├── devices.py      # Device enumeration / validation
├── registry.py/.yaml  # Model compatibility registry (gate + local model discovery)
├── convert.py      # optimum-intel export + weight quantization
├── download.py     # Hugging Face Hub downloads (incl. hf-mirror endpoint)
├── llm.py          # LLMPipeline: generate / chat
├── server.py       # OpenAI-compatible API server (serve)
├── webui.py/.html  # Browser UI (webui)
├── vlm.py          # VLMPipeline: image-text multimodal
├── tts.py          # Text2SpeechPipeline: SpeechT5 / Kokoro / Qwen3-TTS speech synthesis
├── asr.py          # ASRPipeline / WhisperPipeline: Whisper / Qwen3-ASR / SenseVoiceSmall
├── embed.py        # TextEmbeddingPipeline / TextRerankPipeline: retrieval
├── rag.py          # Knowledge bases for retrieval-augmented chat (webui RAG)
└── imagegen.py     # Text2Image / Image2Image
```

## Verified (local machine: Core Ultra 5 125H + Arc Pro iGPU + NPU 3720)

- `devices` / `--help` for all subcommands: ✅
- LLM conversion + INT4 quantization (**Qwen3-0.6B**, reasoning model): ✅ ~55 tok/s on GPU, multi-turn chat OK on CPU, math comparison answered correctly
- `generate` one-shot generation (CPU / GPU, streaming & non-streaming, `--stats`, `--opt perf_mode=...`): ✅ (~50 tok/s @0.5B-int4 on iGPU)
- `chat` multi-turn interaction (incl. `/exit` `/reset` `/system`): ✅
- Diffusion conversion + INT8 quantization (sd-turbo): ✅
- Text-to-image model expansion (LCM-Dreamshaper-v7 / SD-1.5 / SSD-1B, int8 + int4-g64 each): ✅ generation verified on iGPU (LCM 8-step 512px ~19s; SSD-1B 25-step 1024px ~89s); includes the SDXL dual-tokenizer export fix (`tokenizer_2` IR)
- **SD3.5-medium** (gated repo, 2.5B MMDiT + T5-XXL): ✅ both variants generation-verified on iGPU (1024px/28 steps: int8 ~3m22s, int4-g64 ~3m36s); required the SD3 pipeline-class fix and generalized triple-tokenizer export (`tokenizer_2` + `tokenizer_3` IR)
- **FLUX.2-klein-4B** (Apache-2.0, 3.9B distilled, Qwen3 text encoder): ✅ both variants generation-verified on iGPU (1024px/8 steps: int8 ~2m06s, int4-g64 ~2m13s) after upgrading to optimum-intel 2.2.0
- `image` text-to-image / `image2image` (GPU, seed reproducibility): ✅ (512×512×4 steps in seconds)
- **NPU inference (Qwen3-0.6B symmetric INT4)**: ✅ TTFT ~1.5s, ~21 tok/s; `--max-prompt-len` / `--min-response-len` static-shape options verified
- **Qwen3.5-0.8B / Qwen3.5-2B** (new native multimodal `qwen3_5` architecture, sym/asym INT4): ✅ text generation OK on GPU (2B ~33 tok/s; 0.8B NPU compile extremely slow)
- **Qwen3-VL-2B-Instruct INT4**: ✅ text generation OK
- **VLM on NPU** (text mode): ✅ Qwen3-VL-2B / Qwen3-VL-4B int4-sym-g128 — correct output on NPU 3720, first compile 34s/94s (blob-cached in `<model>/cache`), ~5-11s per 40-token answer; qwen3_5 (silent process kill) and gemma4 (garbage output, CPU-fine) stay blocked
- **TTS — SpeechT5** (`microsoft/speecht5_tts`, fp16 encoder/decoder/postnet/vocoder + tokenizer IR): ✅ CPU 4.1s of 16 kHz speech in 2.3s (~28.8k samples/s); GPU works but ~10x slower; default speaker embedding built into GenAI
- **TTS — Kokoro-82M** (fp16 single IR + 54 voice packs): ✅ CPU 4.7s of 24 kHz speech in 2.7s with `--speaker af_heart --language en-us`; default-voice fallback, bad-voice listing and wrong-backend param warnings verified
- **Embeddings — bge-small-en-v1.5** (fp16, 384-dim): ✅ CLS pooling auto-applied from the copied `1_Pooling` config; cosine retrieval ranking semantically correct on CPU/GPU; JSON vector dump verified
- **Rerank — bge-reranker-v2-m3** (fp16, 568M multilingual): ✅ sigmoid scores rank a relevant English doc 0.9999 / Chinese doc 0.80 / irrelevant 0.0000 for an English query; `--top-n` verified on CPU
- **Qwen3-Embedding-0.6B** (fp16 via `convert embed`, 1024-dim): ✅ LAST_TOKEN pooling + official query instruction auto-applied; cosine ranking correct across en+zh (relevant 0.81–0.83 vs irrelevant 0.23)
- **Qwen3-Reranker-0.6B** (int4 via `convert llm`): ✅ official yes/no template auto-applied — P(yes) 0.986/0.969 for relevant en/zh docs vs 0.010 irrelevant (raw query+doc without the template scores near-random; never bypass it)
- **Qwen3-Embedding-4B** (fp16 + int8 via `convert embed`, 2560-dim): ✅ int8 cosine ranking matches fp16 (relevant 0.73 vs irrelevant 0.24–0.31); LAST_TOKEN pooling auto-applied; CPU + iGPU
- **Qwen3-Reranker-4B** (int4 + int8 via `convert llm`): ✅ P(yes) 0.999 relevant vs ≤0.003 irrelevant, en+zh queries, CPU + iGPU
- **Qwen3-VL-Embedding-2B** (fp16 + int8, multimodal): ✅ `EmbeddingPipeline` text+image in one 2048-dim space — text-text 0.76 vs 0.23, cross-modal 2×2 diagonal-dominant (dog query→corgi image 0.76 / cat image 0.22; cat query→cat image 0.62 / corgi image 0.22); int8 matches fp16; `ovtool embed -i` mixes texts and images in one ranking; CPU + iGPU
- **BAAI/bge-m3** (fp16 + int8, 568M multilingual): ✅ CLS pooling auto-applied; en 0.78 vs 0.33; cross-lingual zh query → zh doc 0.79 / en doc 0.56 / irrelevant 0.35; int8 matches fp16; 8192-token context; CPU + iGPU
- **ASR — openai/whisper-small** (fp16 + int8 via the new `convert asr`): ✅ TTS→ASR round-trip against our SpeechT5 output is verbatim-exact on fp16/int8 × CPU/iGPU; int8 iGPU 6.9× realtime (fp16 CPU 2.8×); `--timestamps` segments, `--task translate`, stereo-48k auto-resample all verified; new `ovtool asr` command routes through `ASRPipeline` (falls back to `WhisperPipeline` on older GenAI)
- **google/gemma-4-E2B-it** (VLM, effective-2B MatFormer with per-layer embeddings, full five-variant ladder): ✅ text (en+zh) and **image input** verified on int4-asym-g128 — ~26 tok/s CPU, ~20 tok/s GPU with 0.5s TTFT; the repo's own `chat_template.jinja` (tool-calling capable) renders fine in GenAI
- **VLM image input** (`ovtool vlm -i` and WebUI attachments): ✅ verified end-to-end on iGPU with a synthetic test picture — Gemma-4-E2B-it, **Qwen3-VL-4B and Qwen3.5-4B (all five variants each)** and Qwen2-VL-2B name the shapes and their colors (Qwen3-VL-4B and Qwen2-VL-2B also read the text in the picture back exactly; Qwen3.5-4B sees it but misreads individual characters); Qwen3-VL-4B int4-asym also on CPU (~14 tok/s) and int4-sym on NPU with an image (~9 tok/s warm cache). The 0.8B/2B Qwen VLMs still fail with images and stay registry-gated (known limitations #1)
- **Python 3.13.18 with OpenVINO/GenAI 2026.5.0** (2026-12, after the dev env upgrade): the whole matrix re-run — LLM on GPU/CPU/NPU, VLM with an image on GPU/CPU/NPU, Whisper (zh/en), Kokoro + SpeechT5, embeddings (incl. Qwen3-VL-Embedding with an image), rerankers, SD-Turbo — gives the same outputs as 2026.3.1; exports with optimum-intel 2.3.0 / transformers 5.15.1 verified for Kokoro-82M, Qwen3-0.6B int4-sym and bge-small. One exception: Qwen3 LLMs on NPU (known limitation #9). The same matrix also passes on 3.13.18 with OpenVINO 2026.3.1.
- **Models admitted with GenAI 2026.5 — speech** (2026-12, speeds measured on an idle machine): **Qwen3-ASR-0.6B** (fp16 + int8) — zh + en transcripts correct with punctuation, language auto-detected, 7-12x realtime on iGPU and ~5x on CPU (int8 ~10-13x / ~7x); **SenseVoiceSmall** (fp16 + int8) — zh + en correct, `--itn` punctuation ("开源大模型正在改变软件行业的开发方式，本地推理让数据不必上传到云端，既节省成本，也更安全。"), 20-36x realtime on iGPU and ~20x on CPU; **whisper-large-v3** (fp16 + int8) — zh + en correct with punctuation but no accuracy edge over turbo on the test clips, ~2.5-2.9x realtime on iGPU (int8 ~3.5x, ~1.6x on CPU); **whisper-large-v3-turbo** (fp16 + int8) — int8 ~6-8x realtime on iGPU, ~2.8x on CPU; **Qwen3-TTS-12Hz-0.6B-CustomVoice** (fp16) — zh / en / ja / ko round-trip verified by transcribing the output with whisper-large-v3, GPU and CPU.
- **Qwen2-VL-2B-Instruct image input** (full five-variant ladder): ✅ reads the text in a test picture back exactly on every variant on GPU (awq ~48 tok/s, int4 ~36, int4-sym ~31, int8 ~16, fp16 ~14) and on CPU (~29 tok/s int4); int4-sym on NPU with an image ~17 tok/s.
- **granite-4.0-micro** (LLM, hybrid Mamba-2 / transformer) and **Ministral-3-3B-Instruct-2512** (VLM, Ministral3 + Pixtral), both with the full five-variant ladder: ✅ granite — en + zh answers correct, ~28 tok/s int4 on iGPU (awq / int4-sym ~27, int8 ~15, fp16 ~8.5) and ~19 tok/s on CPU; NPU is not listed (it loads and answers correctly but decodes at ~0.7 tok/s on GenAI 2026.5). Ministral-3 — reads the text in a test picture back exactly on every variant, ~26 tok/s int4 on iGPU (int4-sym ~20, int8 ~13, fp16 ~8) and ~17 tok/s on CPU; int4-sym on NPU with an image ~11 tok/s with `--max-prompt-len 2048` (its pictures take ~1100 prompt tokens, more than the default 1024 budget). Both Hub repos store FP8 weights, so the export needs `accelerate` (in the `[convert]` extra).
- **MiniCPM-V-4.7-1B and MiniCPM-OCR-1.0** (VLMs whose text model mixes GatedDeltaNet linear attention with full attention, both with the full five-variant ladder): ✅ MiniCPM-V-4.7-1B — a 1B on-device VLM that reads the text in a test picture back exactly and names every shape in it on every variant (GPU awq ~67 tok/s, int4 ~61, int4-sym ~43, int8 ~27, fp16 ~24; CPU ~33 tok/s int4). MiniCPM-OCR-1.0 — the task prompt `Text Recognition:` returns the picture's text exactly and free-form questions about a picture are answered too (GPU ~65-71 tok/s int4, int8 ~35, fp16 ~28; CPU ~33 tok/s int4). Neither compiles for NPU (the GatedDeltaNet loop does not fit the NPU compiler's memory scheduler), so NPU is registry-blocked for both. Their export needs transformers ≥ 5.18 / 5.21, i.e. a pinned env with `optimum-intel --no-deps` (known limitations #11).

## Known Limitations (measured 2026-09)

1. **Image input for the small Qwen VLMs (Qwen3-VL-2B, Qwen3.5-0.8B / 2B)**: conversion succeeds and their 4B siblings take images on every variant, but these three fail inside `VLMPipeline` at a `Reshape` node (`minus_one_dim` empty) on GenAI 2026.3.1 and 2026.5.0.0, so the registry keeps them text-only. (The `Argument shapes are inconsistent` error previously recorded for the whole family was ovtool passing NCHW image tensors — fixed, see the implementation notes.) **Text-only mode is unaffected.**
2. **VLM on NPU** (re-measured 2026-09): GenAI 2026.3.1 has a real NPU VLM path (static-KV language model + `MAX_PROMPT_LEN` budget, embedder auto-fallback to CPU; chat mode replays the full history). Verified: **Qwen3-VL-2B/4B int4-sym text mode works** (`ovtool vlm -d NPU`, compile 34s/94s then cached). Two families remain broken and stay registry-blocked: **qwen3_5** (0.8B and 2B both kill the process silently during NPU compile — no Python traceback, driver recovers afterwards) and **gemma4** (compiles and generates but output is garbage on NPU while the same sym weights are correct on CPU — NPU numerics issue). Image input on NPU is verified for Qwen3-VL-4B int4-sym; the small models' image failure (see #1) is not NPU-specific.
3. **FLUX.2-klein export**: fixed by optimum-intel 2.2.0 (FLUX.2 support PR #1809 + dynamic-sequence fix #1846; the old 2.1.0 `pos_embed` tracing failure is gone). FLUX.2-klein-4B converts and generates on iGPU (1024px/8 steps ~2m06s int8 / ~2m13s int4-g64). Note the conversion env pairing: optimum-intel 2.2.0 + diffusers 0.39 (0.40 pulls an LTX2→Gemma4Unified import chain that needs unreleased transformers) + transformers 5.5.4; transformers 5.3+ drops qwen3_5 re-conversion (`pip install transformers==5.2.0` to restore — already-converted models are unaffected). With optimum-intel 2.3.0 pip resolves transformers 5.15.x / huggingface-hub 1.x because optimum-intel caps them at `<5.16` / `<2.0`; the Qwen3-0.6B, bge-small and Kokoro exports are verified on that pairing.
4. **optimum version guards**: optimum-intel 2.1.0 pins stale `MAX_TRANSFORMERS_VERSION` values on newer architectures such as qwen3-vl/qwen2-vl; `convert vlm` relaxes them automatically (`_relax_stale_version_guards`; 2.3.0 dropped the Qwen pins, the relax stays for older releases). qwen3_5 additionally requires transformers==5.2.x (5.3+ removed `Qwen3_5DynamicCache`, while optimum pins `<5.6`; 5.2 satisfies both).
5. **TTS scope of the GenAI release**: 2026.3.1 runs SpeechT5 and Kokoro-82M only. GenAI 2026.5 adds **Qwen3-TTS** through the same `Text2SpeechPipeline`; the **CustomVoice** variants are wired into `ovtool tts` (voice by name, zh / en / ja / ko round-trip verified). The Base and VoiceDesign variants (reference audio or an instruction-only voice design) are not wired up yet. Kokoro zh/ja voices ship in the pack but are not supported end-to-end (G2P); non-English languages (es/fr-fr/hi/it/pt-br) require espeak-ng installed.
6. **Gemma-4 base models ship no chat template**: `google/gemma-4-E2B` (base) carries none in any file and transformers has no Gemma4 default — GenAI chat/VLM inference then fails with `chat_template.empty()`. The `-it` sibling repo has `chat_template.jinja`; `convert vlm` warns when the export lacks a template. The base model is also not instruction-aligned (repeats itself, blank image descriptions) and is therefore not shipped in the models repo — use `-it`.
7. **Qwen3-VL-Reranker has no GenAI pipeline** (measured 2026-10): rerank support in openvino-genai is text-only (`TextRerankPipeline`); the multimodal `EmbeddingPipeline` covers Qwen3-VL-**Embedding** but there is no VL rerank counterpart in 2026.3.1/2026.4.1 (architecture tables list `Qwen3VLModel` under embeddings only). The official OpenVINO notebook for Qwen3-VL-Reranker runs it through a **forked optimum-intel branch** (`openvino-dev-samples/optimum-intel@qwen3vl-reranker`) with a hand-written yes/no-logits scorer over `OVModelForVisualCausalLM` — not a GenAI pipeline, and not wired into ovtool. Re-evaluate when GenAI ships a multimodal rerank pipeline.
8. **Qwen3-VL-Embedding export needs a pinned optimum commit** (2026-10): the optimum-intel **2.2.0 release** bakes the dummy-tracing sequence length into the language-model graph (runtime `reshape` error `(1,N,2048) vs pattern` for any N); the export works with the notebook-pinned commit `f48d93fd` + `transformers==5.0`. The exported IR then runs on any OpenVINO ≥ 2026.3 — only the *conversion* environment is pinned; inference is unaffected. `ovtool convert embed` copies the `preprocessor_config.json` / `video_preprocessor_config.json` the multimodal pipeline needs.
9. **Qwen3 LLMs on NPU are ~20x slower on openvino-genai ≥ 2026.5** (measured 2026-12 on 2026.5.0.0): Qwen3-0.6B int4-sym decodes at 1.2 tok/s and Qwen3-4B int4-sym at 0.5 tok/s, against 23.8 / 9.9 tok/s on 2026.3.1. It is a runtime regression, not an export problem: the same IR is fast on 2026.3.1, a fresh export (optimum-intel 2.3.0 / transformers 5.15.1) is equally slow on 2026.5, `--max-prompt-len 1024…16384` makes no difference, and a raw `LLMPipeline(model, "NPU")` without any ovtool option reproduces it. MiniCPM5-1B (Llama arch) and the Qwen3-VL-4B language model keep their NPU speed; GPU and CPU are unaffected. **Workaround**: `pip install "openvino-genai==2026.3.1.0" "openvino==2026.3.1" "openvino-tokenizers==2026.3.1.0"` (wheels up to Python 3.14; verified on 3.13.18), or run Qwen3 on GPU/CPU.
10. **Kokoro export on Python ≥ 3.13**: the `kokoro` package (0.9.4) and its G2P dependency `misaki` (0.9.4) declare `Requires-Python < 3.13`, so pip refuses them and falls back to the 0.7.x line, whose dependency chain then drags in a source-only numpy. They do work on 3.13.18 (G2P, `KPipeline` synthesis and the full `convert tts hexgrad/Kokoro-82M` export verified): `pip install --ignore-requires-python --no-deps kokoro==0.9.4 misaki==0.9.4`, then `pip install loguru addict espeakng-loader num2words phonemizer-fork spacy "spacy-curated-transformers<0.4"` — the 2.x line of spacy-curated-transformers needs thinc 9 / spaCy 3.9, which has no stable release. Kokoro *inference* needs none of this (phonemization runs inside GenAI).
11. **The GenAI 2026.5 speech families and MiniCPM VLMs need pinned export environments** (measured 2026-12): their exporters insist on transformers versions that conflict with the main env (optimum-intel 2.3.0 caps it at `<5.16`), so convert them in a throw-away venv and run them with the normal install. The speech families share `torch==2.11.0 torchaudio==2.11.0 accelerate==1.12.0 optimum-intel==2.3.0 openvino==2026.5.0 openvino-genai==2026.5.0.0 openvino-tokenizers==2026.5.0.0` plus `pip install --no-deps -e .` and ovtool's own deps; then per family: **Qwen3-ASR** `transformers==4.57.6` + `pip install --no-deps qwen-asr` (+ `nagisa soynlp qwen-omni-utils librosa soundfile`); **Qwen3-TTS** `transformers==4.57.3` exactly + `pip install --no-deps qwen-tts` (+ `einops sox onnxruntime librosa`); **SenseVoiceSmall / Fun-ASR** `pip install funasr` + `--trust-remote-code` (any transformers). **MiniCPM-V-4.7-1B / MiniCPM-OCR-1.0** go the same way for the opposite reason — their architectures need transformers ≥ 5.18 / 5.21, above that cap: `torch==2.11.0 torchvision av`, then `transformers==5.21.1 optimum openvino==2026.5.0 openvino-tokenizers==2026.5.0.0 nncf==3.5.0 datasets accelerate`, then `optimum-intel==2.3.0 --no-deps` (the cap is only a pip constraint; the exporter itself carries both architectures). Inference then works on the main env (`ovtool asr` / `ovtool tts` / `ovtool vlm`, GenAI 2026.5).
12. **Gemma-4 audio input is not in the shipped exports** (2026-12): GenAI 2026.5 added audio input for Gemma-4 — `VLMPipeline.generate(history, audios=[Tensor(...)], ...)` with mono 16 kHz float32 samples (PR #4353) — and the installed optimum-intel 2.3.0 carries the Gemma-4 audio input generators. The `vlm/Gemma-4-E2B-it` artifacts in the models repo were exported in 2026-09, before that support existed, so they contain no audio encoder; text and image input are unaffected. Using audio needs a re-export (`ovtool convert vlm google/gemma-4-E2B-it` in the current env; gated repo, so an HF login) plus audio plumbing in `ovtool vlm`, which is not implemented.

## Implementation Notes (lessons learned)

- **Diffusion tokenizer location**: GenAI's SD pipelines look for `openvino_tokenizer.xml` inside the `tokenizer/` component subfolder, following the `text_encoder → tokenizer` path convention. `ovtool convert image` places it there automatically (LLM/VLM keep it at the model root).
- **openvino_tokenizers extension**: inference modules pre-`import openvino_tokenizers` to register the custom-op extension, preventing Tokenizer load failures.
- **CLIP-style slow tokenizers** require `sentencepiece` / `tiktoken` to convert (added as dependencies).
- The `rng_seed` generation parameter and the `ov.Tensor(N,H,W,C)` image result are adapted to the openvino-genai 2026.3 API.
- **VLM image tensors are `[H, W, 3]` uint8, one per image**: the official `visual_language_chat` sample passes `Tensor(np.array(pic))` on every 2026.x GenAI release — no batch dimension, no channel-first transpose; GenAI resizes and normalizes itself. An NCHW `[1, 3, H, W]` tensor is read as a 1×3 picture: Gemma-4 then describes a blank image without any error, Qwen-VL fails with `Argument shapes are inconsistent`. `vlm.image_to_tensor()` is the single place that builds them (CLI and WebUI).
- **Whisper `language` must be the wrapped token**: GenAI < 2026.4 resolves it against `lang_to_id`, whose keys come from `generation_config.json` as `<|zh|>`; plain codes are only accepted from 2026.4 on (PR #4258). `ovtool asr` wraps `--language zh` accordingly.
- **OpenVINO >= 2026.5 lists each GPU separately** (`GPU.0`, `GPU.1`, ...) instead of a single `GPU` entry while Core still accepts the alias; `resolve_device()` accepts a device when the bare name or any `name.N` subdevice is listed, so `-d GPU` and `HETERO:GPU,CPU` keep working.
- **An ASR export must ship `preprocessor_config.json`**: GenAI builds the feature extractor from it and falls back to Whisper's 80 mel bands without it, so the 128-band `whisper-large-v3` / `-turbo` fail validation at the first conv layer (`Data batch channel count (80) does not match filter input channel count (128)`). `convert asr` copies the file; whisper-small only worked by coincidence because 80 is its real band count.
- **SenseVoiceSmall needs accurate execution on GPU**: the GPU plugin runs f32 graphs in reduced precision by default and the CTC output then collapses to an empty transcript for some clips (CPU is correct). `ovtool asr` sets `EXECUTION_MODE_HINT=ACCURACY` for it on devices that expose the property (2026.5+).
- optimum-intel 2.1.0 does not save the converted tokenizer with `save_pretrained`, so `convert` converts and saves it via openvino-tokenizers itself.
- **optimum-intel drops `model_kwargs` on the Python export path** (`from_pretrained(export=True)` → `_export` → `main_export` forwards no kwargs), which the SpeechT5 exporter requires for the vocoder — `convert tts` therefore calls `optimum.exporters.openvino.main_export` directly, with the library inferred per model (`transformers` vs optimum-intel's `kokoro` detection, without which the model_type-less Kokoro config crashes `AutoConfig`).
- **In-place fp16 re-serialization fails on Windows**: `core.read_model()` keeps the original `.bin` memory-mapped, so `ov.serialize` cannot reopen the same path — serialize to a sibling `.fp16.*` file, release the model, then `os.replace` over the original.
- **GPU TTS results are remote tensors**: `Tensor.data` raises `Not Implemented` on GPU outputs; `tts.py` copies to a host `ov.Tensor` via `copy_to` first (CPU tensors read directly).
- **GenAI does not auto-detect embedding pooling**: `TextEmbeddingPipeline` defaults to CLS regardless of the model. `convert embed` preserves the sentence-transformers `1_Pooling/config.json` next to the IR and `ovtool embed` applies it (bge = CLS, MiniLM = mean), with `--pooling` as override. Rerank scores are post-processed by GenAI itself (sigmoid for single-logit cross-encoders).
- **Broken `tokenizer.json` serialization for tiktoken-backed tokenizers**: under transformers 5.x, `save_pretrained` on tokenizers of newer models such as Qwen3 writes a `tokenizer.json` that encodes to empty results via the tokenizers library (silently broken). `_save_tokenizer` now loads the tokenizer from the original HF repo first and probes each candidate with a non-empty encoding check.
