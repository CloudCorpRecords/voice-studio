# Voice Studio

**Local, private voice cloning** on Apple Silicon — capture a clone, talk with it, and narrate long-form — with an OpenAI-compatible mouth API you can pair with any chat model.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## Why

Cloud voice APIs are fast but not private. Voice Studio keeps **your voice on your Mac**: coach a good capture, bake multi-refs, synthesize with warm **MLX** Qwen3-TTS, and drive replies from any OpenAI-compatible LLM (Underkeel, llama.cpp, etc.).

## Features

- **Capture coach** — 12–20s scripted takes; blocks weak refs
- **Multi-ref bake** — fuse 2+ takes, warm MLX 1.7B for quality
- **Fast + quality** — MLX 0.6B (speed) / 1.7B (quality) with a persistent warm daemon
- **Long-form** — auto chunk + crossfade stitch for longer scripts
- **Voice agent** — mic/text → LLM brain → your clone (mouth)
- **OpenAI-compatible** — `POST /v1/audio/speech` for apps and agents
- **Bench** — compare backends locally

## Architecture

```
Brain (any OpenAI-compatible chat)     Mouth (this repo)
─────────────────────────────────     ──────────────────
Underkeel / llama.cpp / …     → text →  Voice Studio MLX TTS → WAV
```

| Role | Default |
| --- | --- |
| Brain | `VOICE_STUDIO_UNDERKEEL_URL` + `VOICE_STUDIO_UNDERKEEL_MODEL` |
| Mouth | MLX `Qwen3-TTS-12Hz-1.7B-Base-8bit` (quality) or `0.6B` (fast) |

## Requirements

- macOS **Apple Silicon** (MLX path)
- Python **3.12+**
- Node **20+** (UI build)
- Optional: Underkeel (or any OpenAI-compatible chat server) for the agent brain

Upstream models (e.g. Qwen3-TTS) have their own licenses — typically Apache-2.0. Check Hugging Face model cards before redistribution of weights.

## Quick start

### Math Creator (simplest)

```bash
./lab          # setup once
./lab start    # math API → http://127.0.0.1:8787
./lab open     # interactive atelier (/studio)
```

Optional: `./lab lean`, `./lab test`, `./lab doctor`.  
Same venv powers Cursor MCP. Full voice/TTS still uses the section below.

### Full voice studio

```bash
git clone https://github.com/<you>/voice-studio.git
cd voice-studio

# API venv
python3.12 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt

# MLX fast/quality worker (separate venv — avoids transformers conflicts)
python3.12 -m venv .venv-mlx
.venv-mlx/bin/pip install -U pip
.venv-mlx/bin/pip install -r requirements-mlx.txt

# UI
cd apps/web && npm install && npm run build && cd ../..

# Config
cp .env.example .env
# edit VOICE_STUDIO_UNDERKEEL_URL / VOICE_STUDIO_UNDERKEEL_MODEL

# Run
PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -m server.main
# → http://127.0.0.1:8787
```

Hot-reload UI: run the API as above, then `cd apps/web && npm run dev` → http://127.0.0.1:5173

## Pairing with other models

1. Start any OpenAI-compatible chat server (Underkeel recommended on Apple Silicon).
2. Set in `.env`:

```bash
VOICE_STUDIO_UNDERKEEL_URL=http://127.0.0.1:11435
VOICE_STUDIO_UNDERKEEL_MODEL=your-model-id.gguf
```

3. In the **Agent** tab, set **LLM model (brain)** — or call:

```bash
# Brain
curl http://127.0.0.1:11435/v1/chat/completions -d '...'

# Mouth (cloned voice)
curl -X POST http://127.0.0.1:8787/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"mlx","voice":"<voice_id>","input":"Hello from my clone.","quality":"quality"}' \
  --output out.wav
```

## Human-like clones

1. Record **two** clean **12–20s** takes (coach script).
2. **Save voice** → **Add multi-ref** for the second take.
3. **Bake for quality** (fuses refs + warms 1.7B).
4. Generate / Talk with **Quality 1.7B** (best-of-2 on by default).

Short single refs (~3s) work as a demo but will not sound human-indistinguishable.

## Long-form

Scripts ≥ ~400 characters automatically use **chunk → synthesize → crossfade stitch**. Force with `"long_form": true` on `/api/synthesize`.

## API (selected)

| Endpoint | Purpose |
| --- | --- |
| `POST /api/voices` | Create voice (coach-gated) |
| `POST /api/voices/{id}/refs` | Add multi-ref |
| `POST /api/train/voice` | Bake voice (fuse + warm) |
| `POST /api/synthesize` | TTS (`long_form`, `best_of`, `quality`) |
| `POST /api/agent/turn` | LLM → TTS (`llm_model` optional) |
| `POST /api/agent/voice-turn` | Mic → ASR → LLM → TTS |
| `POST /v1/audio/speech` | OpenAI-style TTS → WAV |

## Layout

```
apps/web/          React studio UI
server/            FastAPI, MLX daemon, backends
requirements.txt   Main API deps
requirements-mlx.txt  Apple Silicon worker deps
voices/            Local clones (gitignored)
outputs/           Generations (gitignored)
docs/              Design notes
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Issues and PRs welcome.

## License

[MIT](LICENSE) © Voice Studio contributors

Model weights and third-party packages remain under their own licenses.
