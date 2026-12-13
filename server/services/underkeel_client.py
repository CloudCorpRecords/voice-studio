from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from server.config import settings


class UnderkeelError(RuntimeError):
    pass


async def health() -> dict[str, Any]:
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            r = await client.get(f"{settings.underkeel_url}/v1/models")
            r.raise_for_status()
            return {"ok": True, "models": r.json()}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}


def _messages(prompt: str, system: str | None) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    return messages


async def chat(prompt: str, *, system: str | None = None, model: str | None = None) -> str:
    payload = {
        "model": model or settings.underkeel_model,
        "messages": _messages(prompt, system),
        "temperature": 0.4,
        "stream": False,
    }
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            r = await client.post(f"{settings.underkeel_url}/v1/chat/completions", json=payload)
            r.raise_for_status()
            data = r.json()
            return data["choices"][0]["message"]["content"].strip()
    except Exception as exc:  # noqa: BLE001
        raise UnderkeelError(
            f"Underkeel request failed ({exc}). Start it with: underkeel serve --model {settings.underkeel_model}"
        ) from exc


async def chat_stream(
    prompt: str,
    *,
    system: str | None = None,
    model: str | None = None,
) -> AsyncIterator[str]:
    """Yield text deltas from an OpenAI-compatible streaming chat completion."""
    payload = {
        "model": model or settings.underkeel_model,
        "messages": _messages(prompt, system),
        "temperature": 0.4,
        "stream": True,
    }
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            async with client.stream(
                "POST",
                f"{settings.underkeel_url}/v1/chat/completions",
                json=payload,
            ) as response:
                if response.status_code >= 400:
                    body = (await response.aread()).decode("utf-8", errors="replace")[:500]
                    raise UnderkeelError(f"Underkeel stream failed ({response.status_code}): {body}")
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    if line.startswith("data:"):
                        data = line[5:].strip()
                    else:
                        data = line.strip()
                    if not data or data == "[DONE]":
                        if data == "[DONE]":
                            break
                        continue
                    try:
                        obj = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    choices = obj.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    piece = delta.get("content")
                    if piece:
                        yield piece
    except UnderkeelError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise UnderkeelError(
            f"Underkeel stream failed ({exc}). Start it with: underkeel serve --model {settings.underkeel_model}"
        ) from exc


async def suggest_recording_script(seconds: int = 15, language: str = "English") -> str:
    system = (
        "You write short, natural reading scripts for voice cloning reference audio. "
        "No stage directions. No quotes. Plain prose only."
    )
    prompt = (
        f"Write a {seconds}-second spoken script in {language} for recording a voice clone sample. "
        "Cover varied vowels, consonants, and punctuation. Keep it warm and conversational."
    )
    return await chat(prompt, system=system)


async def rewrite_for_speech(text: str) -> str:
    system = (
        "Rewrite text so it sounds natural when spoken aloud. "
        "Expand abbreviations, smooth awkward clauses, keep meaning. Return only the rewritten text."
    )
    return await chat(text, system=system)


async def summarize_bench(report_json: str) -> str:
    system = (
        "You summarize local TTS bench runs for an engineer. "
        "Highlight winner by RTF and subjective notes if present. Be concise."
    )
    return await chat(report_json, system=system)
