from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="VOICE_STUDIO_", env_file=".env", extra="ignore")

    root: Path = ROOT
    voices_dir: Path = ROOT / "voices"
    outputs_dir: Path = ROOT / "outputs"
    benches_dir: Path = ROOT / "benches"
    math_lab_dir: Path = ROOT / "math_lab"
    underkeel_url: str = "http://127.0.0.1:11434"
    underkeel_model: str = "qwen3:0.6b"
    qwen_model: str = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
    qwen_model_fast: str = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
    # MLX fast path (Apple Silicon)
    mlx_python: Path = ROOT / ".venv-mlx" / "bin" / "python"
    mlx_model_fast: str = "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-8bit"
    mlx_model_quality: str = "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit"
    mlx_infer_timeout_s: int = 600
    mlx_train_timeout_s: int = 3600
    default_backend: str = "mlx"
    default_quality: str = "quality"
    whisper_model: str = "base.en"
    max_concurrent_synth: int = 1
    host: str = "127.0.0.1"
    port: int = 8787


settings = Settings()
settings.voices_dir.mkdir(parents=True, exist_ok=True)
settings.outputs_dir.mkdir(parents=True, exist_ok=True)
settings.benches_dir.mkdir(parents=True, exist_ok=True)
settings.math_lab_dir.mkdir(parents=True, exist_ok=True)
(settings.benches_dir / "scripts").mkdir(parents=True, exist_ok=True)
(settings.benches_dir / "runs").mkdir(parents=True, exist_ok=True)
(settings.math_lab_dir / "certs").mkdir(parents=True, exist_ok=True)
(settings.math_lab_dir / "exports").mkdir(parents=True, exist_ok=True)
