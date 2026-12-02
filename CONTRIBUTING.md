# Contributing

Thanks for helping make Voice Studio better.

## Dev setup

1. Python 3.12+ on Apple Silicon recommended for the MLX path.
2. `python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`
3. Optional fast path: `python3.12 -m venv .venv-mlx && .venv-mlx/bin/pip install -r requirements-mlx.txt`
4. `cd apps/web && npm install && npm run build`
5. Copy `.env.example` → `.env` and point `VOICE_STUDIO_UNDERKEEL_*` at your OpenAI-compatible LLM server.
6. `PYTHONPATH=. .venv/bin/python -m server.main` → http://127.0.0.1:8787

## Guidelines

- Prefer small, focused PRs (feat / fix / docs / chore).
- Do not commit voices, outputs, `.env`, or model weights.
- Keep imports at the top of modules.
- For TypeScript unions/enums, handle switches exhaustively.

## License

By contributing, you agree your contributions are licensed under the MIT License.
