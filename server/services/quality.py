from __future__ import annotations

import re
from pathlib import Path

import librosa
import numpy as np

from server.services import whisper_asr


def _normalize_text(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9'\s]", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s


def wer(reference: str, hypothesis: str) -> float:
    ref = _normalize_text(reference).split()
    hyp = _normalize_text(hypothesis).split()
    if not ref:
        return 0.0 if not hyp else 1.0
    n, m = len(ref), len(hyp)
    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    for i in range(n + 1):
        dp[i, 0] = i
    for j in range(m + 1):
        dp[0, j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i, j] = min(
                dp[i - 1, j] + 1,
                dp[i, j - 1] + 1,
                dp[i - 1, j - 1] + cost,
            )
    return float(dp[n, m] / n)


def speaker_similarity(ref_wav: Path, gen_wav: Path) -> float:
    """Lightweight speaker similarity via mel-cepstral cosine (no cloud)."""
    y_ref, sr = librosa.load(str(ref_wav), sr=16000, mono=True)
    y_gen, _ = librosa.load(str(gen_wav), sr=16000, mono=True)
    if len(y_ref) < 1600 or len(y_gen) < 1600:
        return 0.0
    mfcc_ref = librosa.feature.mfcc(y=y_ref, sr=sr, n_mfcc=20)
    mfcc_gen = librosa.feature.mfcc(y=y_gen, sr=sr, n_mfcc=20)
    v_ref = np.mean(mfcc_ref, axis=1)
    v_gen = np.mean(mfcc_gen, axis=1)
    denom = float(np.linalg.norm(v_ref) * np.linalg.norm(v_gen)) + 1e-8
    sim = float(np.dot(v_ref, v_gen) / denom)
    # Map cosine [-1,1] roughly into [0,1] for UI scoring
    return max(0.0, min(1.0, (sim + 1.0) / 2.0))


def score_candidate(
    *,
    text: str,
    ref_wav: Path,
    gen_wav: Path,
) -> dict:
    hyp = whisper_asr.transcribe(gen_wav, language="en")
    w = wer(text, hyp)
    sim = speaker_similarity(ref_wav, gen_wav)
    # Higher is better: reward similarity, penalize WER
    composite = 0.65 * sim + 0.35 * max(0.0, 1.0 - w)
    return {
        "wer": w,
        "similarity": sim,
        "composite": composite,
        "transcript": hyp,
    }
