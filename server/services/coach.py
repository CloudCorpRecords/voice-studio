from __future__ import annotations

import re
from dataclasses import dataclass

from server.services.audio import AudioReport

# Coverage script designed for English cloning (vowels, stops, fricatives, nasals).
COACH_SCRIPT = (
    "The quick brown fox jumps over the lazy dog near the riverbank. "
    "Please call Stella and ask her to bring three red apples, five oranges, "
    "and six yellow bananas from the market today. "
    "I want clear audio — no whisper, no shout — just my natural speaking voice."
)

MIN_DURATION = 12.0
TARGET_DURATION = 18.0
MAX_DURATION = 35.0
MIN_RMS = 0.02
MAX_PEAK = 0.99
MIN_PEAK = 0.08


@dataclass
class CoachVerdict:
    passed: bool
    score: float
    blockers: list[str]
    tips: list[str]
    script: str


def coverage_tips(transcript: str) -> list[str]:
    tips: list[str] = []
    t = transcript.lower()
    if len(re.findall(r"[aeiou]", t)) < 40:
        tips.append("Add more vowel variety — read the full coach script once through.")
    if not re.search(r"[sSzZ]", transcript):
        tips.append("Include words with s/z sounds for fricative coverage.")
    if not re.search(r"\d|three|five|six", t):
        tips.append("Include a few numbers — they stress rhythm and enunciation.")
    if len(t.split()) < 25:
        tips.append("Transcript looks short — speak the full script without skipping lines.")
    return tips


def evaluate_take(report: AudioReport, transcript: str = "") -> CoachVerdict:
    blockers: list[str] = []
    tips: list[str] = []
    score = 100.0

    if report.duration_s < MIN_DURATION:
        blockers.append(
            f"Too short ({report.duration_s:.1f}s). Record at least {MIN_DURATION:.0f}s "
            f"(ideal ~{TARGET_DURATION:.0f}s)."
        )
        score -= 35
    elif report.duration_s < TARGET_DURATION:
        tips.append(f"Good start — {TARGET_DURATION:.0f}s usually clones more stably than {report.duration_s:.0f}s.")
        score -= 8

    if report.duration_s > MAX_DURATION:
        tips.append("Long take — trim to the cleanest 15–25 seconds before saving.")
        score -= 5

    if report.rms < MIN_RMS or report.peak < MIN_PEAK:
        blockers.append("Too quiet / mostly silence. Move closer or raise input gain.")
        score -= 40
    if report.peak >= MAX_PEAK:
        blockers.append("Clipping detected. Re-record a bit quieter.")
        score -= 30

    tips.extend(coverage_tips(transcript))
    score -= 4 * len(tips)
    score = max(0.0, min(100.0, score))
    passed = len(blockers) == 0 and score >= 55
    if passed and not tips:
        tips.append(
            "Take looks strong — save it, then record a second 12–20s take "
            "(Add multi-ref). Two refs sound much more human than one."
        )
    elif passed:
        tips.append("Next: add a second clean take with Add multi-ref (different pacing helps).")
    return CoachVerdict(
        passed=passed,
        score=round(score, 1),
        blockers=blockers,
        tips=tips,
        script=COACH_SCRIPT,
    )


def verdict_dict(v: CoachVerdict) -> dict:
    return {
        "passed": v.passed,
        "score": v.score,
        "blockers": v.blockers,
        "tips": v.tips,
        "script": v.script,
        "targets": {
            "min_duration_s": MIN_DURATION,
            "ideal_duration_s": TARGET_DURATION,
            "max_duration_s": MAX_DURATION,
        },
    }
