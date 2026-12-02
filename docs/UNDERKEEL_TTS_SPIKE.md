# Underkeel TTS spike

## Why Underkeel fits

Qwen3-TTS 12 Hz is not a diffusion UNet — its **Talker** is a Qwen3 decoder that emits one semantic codec token per 80 ms frame. A 5-layer **Code Predictor** expands each frame into 15 acoustic codes. **Code2Wav** (SEANet / DAC-style) reconstructs 24 kHz audio.

Underkeel already specializes Qwen3 matvec + FlashAttention-2 on Metal. That is the accelerant surface for local ElevenLabs-class cloning on Apple Silicon.

## GGUF layout (from qwentts.cpp)

- Talker GGUF: `general.architecture = qwen3-tts`
- Codec head vocab: 3072
- 16 code groups (1 semantic + 15 acoustic)
- Shared tokenizer GGUF: `qwen-tokenizer-12hz-*.gguf`
- Keep RVQ codebooks / speaker encoder at F32 (quantization destroys clone fidelity)

## Phased integration

1. **Hybrid (shipped in Voice Studio)** — `backend=underkeel` probes `POST {underkeel}/v1/audio/speech`; on 404 falls back to Qwen3-TTS MPS and tags `underkeel-hybrid`.
2. **Talker on Keel** — load `qwen3-tts` Talker weights through Underkeel's Qwen3 path + codec LM head; emit token stream.
3. **Code Predictor** — 5-layer Qwen3 MTP for acoustic codes.
4. **Code2Wav** — native Metal ops (`SNAKE`, etc.) or keep MLX/Python decode until Metal codec lands.

## Convert checkpoints

Use [qwentts.cpp](https://github.com/ServeurpersoCom/qwentts.cpp) `convert.py` / `quantize.sh`, then:

```bash
underkeel import ./qwen-talker-1.7b-base-q4_k_m.gguf
```

## Success metric

Same Voice Studio bench script: **Underkeel native RTF vs PyTorch MPS vs MLX** on M4 Max, identical reference wav.