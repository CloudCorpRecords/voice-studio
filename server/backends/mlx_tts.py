from __future__ import annotations

import json
import os
import select
import subprocess
import threading
import time
from pathlib import Path

from server.backends.base import SynthResult, TTSBackend
from server.config import settings


class MlxTTSBackend(TTSBackend):
    """Fast Apple Silicon inference via a persistent mlx-audio worker."""

    name = "mlx"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._last_error: str | None = None
        self._warm = False
        self._proc: subprocess.Popen[str] | None = None
        self._req_id = 0
        self._loaded_model: str | None = None
        self._loaded_adapter: str | None = None

    def available(self) -> bool:
        return settings.mlx_python.exists() and (settings.root / "server" / "mlx_worker.py").exists()

    def status(self) -> dict:
        alive = self._proc is not None and self._proc.poll() is None
        return {
            "available": self.available(),
            "python": str(settings.mlx_python),
            "warm": self._warm and alive,
            "daemon": alive,
            "loaded_model": self._loaded_model,
            "loaded_adapter": self._loaded_adapter,
            "last_error": self._last_error,
            "fast_model": settings.mlx_model_fast,
            "quality_model": settings.mlx_model_quality,
        }

    def _env(self) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items()}
        env["PYTHONPATH"] = str(settings.root)
        env["PYTHONUNBUFFERED"] = "1"
        return env

    def _ensure_daemon(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self._proc = subprocess.Popen(
            [str(settings.mlx_python), "-m", "server.mlx_worker", "serve"],
            cwd=str(settings.root),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=self._env(),
        )
        assert self._proc.stdout is not None
        # Wait for ready JSON (skip any stray non-JSON noise)
        deadline = time.time() + 30
        data = None
        while time.time() < deadline:
            ready = self._proc.stdout.readline()
            if not ready:
                break
            ready = ready.strip()
            if not ready or not ready.startswith("{"):
                continue
            try:
                data = json.loads(ready)
            except json.JSONDecodeError:
                continue
            break
        if not data or not data.get("ok"):
            err = ""
            if self._proc.stderr:
                try:
                    if select.select([self._proc.stderr], [], [], 0.2)[0]:
                        err = self._proc.stderr.read(2000)
                except Exception:  # noqa: BLE001
                    err = ""
            try:
                self._proc.kill()
            except Exception:  # noqa: BLE001
                pass
            self._proc = None
            raise RuntimeError(err or (data or {}).get("error") or "mlx daemon failed to start")

    def _rpc(self, cmd: str, payload: dict, timeout: int) -> dict:
        self._ensure_daemon()
        assert self._proc is not None and self._proc.stdin and self._proc.stdout
        self._req_id += 1
        req_id = str(self._req_id)
        line = json.dumps({"id": req_id, "cmd": cmd, "payload": payload}) + "\n"

        def _fail(msg: str) -> None:
            self._last_error = msg
            # Recycle daemon on hard failures
            try:
                if self._proc and self._proc.poll() is None:
                    self._proc.kill()
            except Exception:  # noqa: BLE001
                pass
            self._proc = None
            self._warm = False
            raise RuntimeError(msg)

        try:
            self._proc.stdin.write(line)
            self._proc.stdin.flush()
        except BrokenPipeError as exc:
            _fail(f"mlx daemon pipe broken: {exc}")

        # Blocking readline with wall-clock timeout via thread join pattern
        result_box: dict[str, str | None] = {"line": None, "err": None}

        def _read() -> None:
            try:
                assert self._proc and self._proc.stdout
                result_box["line"] = self._proc.stdout.readline()
            except Exception as exc:  # noqa: BLE001
                result_box["err"] = str(exc)

        # Read until a JSON object line arrives (ignore progress spam if any leaks)
        deadline = time.time() + timeout
        data = None
        while time.time() < deadline:
            remaining = max(0.1, deadline - time.time())
            result_box["line"] = None
            result_box["err"] = None
            reader = threading.Thread(target=_read, daemon=True)
            reader.start()
            reader.join(timeout=remaining)
            if reader.is_alive():
                _fail(f"mlx daemon timeout after {timeout}s ({cmd})")
            if result_box["err"]:
                _fail(str(result_box["err"]))
            raw = (result_box["line"] or "").strip()
            if not raw:
                err = ""
                if self._proc and self._proc.stderr:
                    try:
                        if select.select([self._proc.stderr], [], [], 0.05)[0]:
                            err = self._proc.stderr.read(2000)
                    except Exception:  # noqa: BLE001
                        err = ""
                _fail(err or "empty mlx daemon response")
            if not raw.startswith("{"):
                continue
            try:
                candidate = json.loads(raw)
            except json.JSONDecodeError:
                continue
            # Match request id when present
            if candidate.get("id") not in (None, req_id) and cmd != "ping":
                continue
            data = candidate
            break
        if data is None:
            _fail(f"mlx daemon timeout after {timeout}s ({cmd})")
        if not data.get("ok"):
            self._last_error = data.get("error") or "mlx worker failed"
            raise RuntimeError(self._last_error)
        self._last_error = None
        return data

    def warm(self, model_id: str | None = None, adapter_path: str | None = None) -> dict:
        model_id = model_id or settings.mlx_model_fast
        with self._lock:
            data = self._rpc(
                "warm",
                {"model_id": model_id, "adapter_path": adapter_path},
                timeout=settings.mlx_infer_timeout_s,
            )
            self._warm = True
            self._loaded_model = model_id
            self._loaded_adapter = adapter_path
            return {**self.status(), "load_s": data.get("load_s")}

    def synthesize(
        self,
        *,
        text: str,
        language: str,
        ref_audio: Path,
        ref_text: str,
        out_path: Path,
        model_id: str | None = None,
        adapter_path: Path | str | None = None,
    ) -> SynthResult:
        model_id = model_id or settings.mlx_model_fast
        adapter = str(adapter_path) if adapter_path else None
        with self._lock:
            t0 = time.perf_counter()
            data = self._rpc(
                "infer",
                {
                    "model_id": model_id,
                    "text": text,
                    "ref_audio": str(ref_audio),
                    "ref_text": ref_text,
                    "out_path": str(out_path),
                    "language": language,
                    "adapter_path": adapter,
                },
                timeout=settings.mlx_infer_timeout_s,
            )
            self._warm = True
            self._loaded_model = model_id
            self._loaded_adapter = adapter
            latency = float(data.get("latency_s") or (time.perf_counter() - t0))
            ttfa = data.get("ttfa_s")
            return SynthResult(
                path=out_path,
                sample_rate=int(data.get("sample_rate") or 24000),
                duration_s=float(data.get("duration_s") or 0.0),
                latency_s=latency,
                backend="mlx",
                model=model_id,
                ttfa_s=float(ttfa) if ttfa is not None else None,
            )

    def train(self, payload: dict) -> dict:
        with self._lock:
            data = self._rpc("train", payload, timeout=settings.mlx_train_timeout_s)
            # Training drops cache inside worker; mark cold until next warm/infer
            self._warm = False
            self._loaded_model = None
            self._loaded_adapter = None
            return data


backend = MlxTTSBackend()
