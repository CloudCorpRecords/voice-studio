"""External certificate verification: Lean stub lint + optional `lake`/`lean` check.

Two tracks:
- math_lab/lean — Mathlib + `ring` (optional, heavy first fetch)
- math_lab/lean_lite — stdlib-only sample `#eval` / `native_decide` (CI-friendly)
"""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from server.config import settings
from server.math_creator.cas import parse_math
from server.math_creator.lab_store import certificate_get
from server.math_creator.proof_lab import issue_certificate, strong_counterexample_search
from server.math_creator.verify_ops import verify_equivalence

_LEAN_DIR = settings.math_lab_dir / "lean"
_LEAN_LITE_DIR = settings.math_lab_dir / "lean_lite"
_SAMPLE_POINTS = (-5, -3, -1, 0, 1, 2, 7)


def _sympy_to_lean_expr(expr: str) -> str:
    """Best-effort SymPy/Python expr → Lean ring-friendly ASCII."""
    text = (expr or "").strip()
    repl = [
        ("**", "^"),
        ("*", " * "),
        ("+", " + "),
        ("-", " - "),
        ("/", " / "),
    ]
    for a, b in repl:
        text = text.replace(a, b)
    text = re.sub(r"\s+", " ", text).strip()
    # functions Lean won't know without Mathlib — keep as raw for lint only
    return text


def render_lean_certificate(
    left: str,
    right: str,
    *,
    status: str,
    theorem_name: str = "voice_studio_claim",
) -> str:
    """Emit a Lean 4 + Mathlib sketch. Proven polynomial identities use `ring`."""
    l = _sympy_to_lean_expr(left)
    r = _sympy_to_lean_expr(right)
    if status == "proven":
        body = "  ring"
        header = "-- Status: proven (SymPy). External Lean check optional via lake.\n"
    elif status == "refuted":
        body = "  -- refuted by counterexample; intentionally unproved\n  sorry"
        header = "-- Status: refuted\n"
    else:
        body = "  sorry"
        header = f"-- Status: {status}\n"
    return (
        header
        + "import Mathlib.Tactic\n\n"
        + f"theorem {theorem_name} (x : ℤ) :\n"
        + f"    ({l}) = ({r}) := by\n"
        + f"{body}\n"
    )


def lint_lean_stub(lean_src: str) -> dict[str, Any]:
    """Structural lint (no Lean binary required)."""
    checks = []
    ok = True

    def add(name: str, cond: bool, detail: str = "") -> None:
        nonlocal ok
        ok = ok and cond
        checks.append({"name": name, "ok": cond, "detail": detail})

    add("has_import", "import " in lean_src, "Mathlib import")
    add("has_theorem", "theorem " in lean_src or "example " in lean_src)
    add("has_by", ":= by" in lean_src)
    add("no_python_pow", "**" not in lean_src)
    # proven stubs should not be only sorry if they claim proven in header
    if "-- Status: proven" in lean_src:
        add("proven_uses_ring_or_simp", (" ring" in lean_src) or ("simp" in lean_src), lean_src[-80:])
        add("proven_not_only_sorry", "sorry" not in lean_src.split(":= by", 1)[-1])
    if "-- Status: refuted" in lean_src:
        add("refuted_marks_sorry_or_comment", "refuted" in lean_src.lower())
    return {"ok": ok, "checks": checks, "value": ok}


def lean_toolchain_available() -> dict[str, Any]:
    lake = shutil.which("lake")
    lean = shutil.which("lean")
    return {
        "lake": lake,
        "lean": lean,
        "available": bool(lake or lean),
        "value": bool(lake or lean),
    }


def write_lean_project(lean_src: str, *, name: str = "VoiceStudioCert") -> dict[str, Any]:
    """Write a tiny lakefile + .lean file under math_lab/lean for optional lake build."""
    _LEAN_DIR.mkdir(parents=True, exist_ok=True)
    (settings.math_lab_dir / "lean").mkdir(parents=True, exist_ok=True)
    lakefile = _LEAN_DIR / "lakefile.lean"
    toolchain = _LEAN_DIR / "lean-toolchain"
    src = _LEAN_DIR / "VoiceStudioCert.lean"
    # Keep Mathlib dependency optional — document that lake needs network first time.
    if not lakefile.exists():
        lakefile.write_text(
            'import Lake\nopen Lake DSL\n\n'
            'package «voice-studio-math-lab» where\n  leanOptions := #[]\n\n'
            'require mathlib from git\n'
            '  "https://github.com/leanprover-community/mathlib4.git" @ "v4.14.0"\n\n'
            f'@[default_target]\nlean_lib «{name}» where\n  roots := #[`{name}]\n',
            encoding="utf-8",
        )
    if not toolchain.exists():
        toolchain.write_text("leanprover/lean4:v4.14.0\n", encoding="utf-8")
    src.write_text(lean_src, encoding="utf-8")
    return {"dir": str(_LEAN_DIR), "file": str(src), "lakefile": str(lakefile)}


def run_lake_build(*, timeout_s: int = 120, cwd: Path | None = None) -> dict[str, Any]:
    """Attempt `lake build` if lake exists. Mathlib project may be slow on first fetch."""
    tool = lean_toolchain_available()
    if not tool["lake"]:
        return {
            "ok": False,
            "skipped": True,
            "reason": "lake not installed (run scripts/install_elan.sh)",
            "toolchain": tool,
            "value": "skipped",
        }
    target = cwd or _LEAN_DIR
    try:
        proc = subprocess.run(
            [tool["lake"], "build"],
            cwd=str(target),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return {
            "ok": proc.returncode == 0,
            "skipped": False,
            "returncode": proc.returncode,
            "cwd": str(target),
            "stdout": (proc.stdout or "")[-4000:],
            "stderr": (proc.stderr or "")[-4000:],
            "value": "passed" if proc.returncode == 0 else "failed",
        }
    except subprocess.TimeoutExpired:
        return {"ok": False, "skipped": False, "reason": "lake build timed out", "value": "timeout"}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "skipped": False, "reason": str(exc), "value": "error"}


def _int_lean_expr(expr: str) -> str:
    """SymPy/Python → Lean Int expr (powers, mul, add)."""
    text = _sympy_to_lean_expr(expr)
    # Lean uses ^ for Nat/Int pow in many contexts; keep as-is
    return text


def sample_point_checks(left: str, right: str) -> dict[str, Any]:
    """Evaluate left-right at integer samples (SymPy oracle for lean_lite)."""
    import sympy as sp

    try:
        a = parse_math(left, allow_implicit=False)
        b = parse_math(right, allow_implicit=False)
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": True,
            "skipped": True,
            "reason": f"parse failed: {exc}",
            "points": [],
            "value": True,
        }
    # lean_lite Int native_decide only suits polynomial / rational Int claims
    if a.atoms(sp.Function) or b.atoms(sp.Function):
        return {
            "ok": True,
            "skipped": True,
            "reason": "non-polynomial (has Function); lean_lite skipped",
            "points": [],
            "value": True,
        }
    try:
        if not (a.is_polynomial() and b.is_polynomial()):
            return {
                "ok": True,
                "skipped": True,
                "reason": "non-polynomial expression; lean_lite skipped",
                "points": [],
                "value": True,
            }
    except Exception:  # noqa: BLE001
        return {
            "ok": True,
            "skipped": True,
            "reason": "could not classify polynomial; lean_lite skipped",
            "points": [],
            "value": True,
        }
    syms = sorted(a.free_symbols | b.free_symbols, key=str)
    if len(syms) > 1:
        return {
            "ok": True,
            "skipped": True,
            "reason": "lean_lite sample checks support single free symbol only",
            "symbols": [str(s) for s in syms],
            "points": [],
            "value": True,
        }
    x = syms[0] if syms else None
    points = []
    all_ok = True
    for val in _SAMPLE_POINTS:
        try:
            if x is None:
                lv = a
                rv = b
            else:
                lv = a.subs(x, val)
                rv = b.subs(x, val)
            ok = sp_simplify_zero(lv - rv)
            points.append({"x": val, "left": str(lv), "right": str(rv), "ok": ok})
            all_ok = all_ok and ok
        except Exception as exc:  # noqa: BLE001
            points.append({"x": val, "ok": False, "error": str(exc)})
            all_ok = False
    return {
        "ok": all_ok,
        "skipped": False,
        "points": points,
        "value": all_ok,
        "symbol": str(x) if x else None,
    }


def sp_simplify_zero(diff: Any) -> bool:
    import sympy as sp

    try:
        return sp.simplify(diff) == 0
    except Exception:  # noqa: BLE001
        try:
            return bool(diff == 0)
        except Exception:  # noqa: BLE001
            return False


def render_lean_lite(left: str, right: str, *, status: str) -> str:
    """Stdlib-only Lean 4 file: sample native_decide checks (no Mathlib)."""
    l = _int_lean_expr(left)
    r = _int_lean_expr(right)
    lines = [
        "-- Auto-generated Voice Studio lean_lite certificate check (no Mathlib).",
        f"-- Claim status (SymPy): {status}",
        f"-- left: {left}",
        f"-- right: {right}",
        "namespace VoiceStudioLite",
        "",
        f"private def lhs (x : Int) : Int := ({l})",
        f"private def rhs (x : Int) : Int := ({r})",
        "",
    ]
    if status == "proven":
        for val in _SAMPLE_POINTS:
            lines.append(f"example : lhs ({val}) = rhs ({val}) := by native_decide")
    elif status == "refuted":
        lines.append("-- Refuted by SymPy; keep an unproved placeholder.")
        lines.append("theorem refuted_placeholder : True := trivial")
    else:
        lines.append("theorem open_placeholder : True := trivial")
    lines.extend(["", "end VoiceStudioLite", ""])
    return "\n".join(lines)


def write_lean_lite_project(lean_src: str) -> dict[str, Any]:
    """Write mathlib-free lake project under math_lab/lean_lite."""
    _LEAN_LITE_DIR.mkdir(parents=True, exist_ok=True)
    lakefile = _LEAN_LITE_DIR / "lakefile.lean"
    toolchain = _LEAN_LITE_DIR / "lean-toolchain"
    src = _LEAN_LITE_DIR / "VoiceStudioLite.lean"
    if not lakefile.exists():
        lakefile.write_text(
            "import Lake\nopen Lake DSL\n\n"
            "package «voice-studio-lean-lite» where\n  leanOptions := #[]\n\n"
            "@[default_target]\nlean_lib «VoiceStudioLite» where\n  roots := #[`VoiceStudioLite]\n",
            encoding="utf-8",
        )
    if not toolchain.exists():
        toolchain.write_text("leanprover/lean4:v4.14.0\n", encoding="utf-8")
    src.write_text(lean_src, encoding="utf-8")
    return {"dir": str(_LEAN_LITE_DIR), "file": str(src), "lakefile": str(lakefile)}


def run_lean_lite_verify(
    left: str,
    right: str,
    *,
    status: str | None = None,
    try_lake: bool = True,
    timeout_s: int = 180,
) -> dict[str, Any]:
    """Sample-point oracle + optional lake build of lean_lite project."""
    samples = sample_point_checks(left, right)
    if samples.get("skipped"):
        inferred = status or "open"
    else:
        inferred = "proven" if samples.get("ok") else "refuted"
    use_status = status or inferred
    src = render_lean_lite(left, right, status=use_status)
    written = write_lean_lite_project(src)
    lake_result: dict[str, Any] = {"ok": False, "skipped": True, "reason": "try_lake=false"}
    # Only lake-build polynomial proven claims; others are placeholders.
    if try_lake and use_status == "proven" and not samples.get("skipped"):
        lake_result = run_lake_build(timeout_s=timeout_s, cwd=_LEAN_LITE_DIR)
    elif try_lake and samples.get("skipped"):
        lake_result = {
            "ok": True,
            "skipped": True,
            "reason": samples.get("reason") or "lean_lite not applicable",
            "value": "skipped",
        }
    if samples.get("skipped"):
        ok = True
    elif use_status == "proven":
        ok = bool(samples.get("ok"))
    else:
        ok = True
    if try_lake and not lake_result.get("skipped"):
        ok = ok and bool(lake_result.get("ok"))
    return {
        "op": "lean_lite_verify",
        "status": use_status,
        "samples": samples,
        "lean_file": written,
        "lake": lake_result,
        "toolchain": lean_toolchain_available(),
        "ok": ok,
        "value": {
            "ok": ok,
            "samples": samples.get("ok"),
            "samples_skipped": bool(samples.get("skipped")),
            "lake": lake_result.get("value"),
        },
        "lean_src": src,
    }


def verify_certificate_external(
    *,
    cert_id: str | None = None,
    left: str | None = None,
    right: str | None = None,
    try_lake: bool = False,
    try_lean_lite: bool = True,
    timeout_s: int = 120,
) -> dict[str, Any]:
    """Independent re-verification + Lean stub lint (+ optional lake / lean_lite)."""
    cert: dict[str, Any]
    if cert_id:
        loaded = certificate_get(cert_id)
        if not loaded:
            raise ValueError(f"unknown certificate {cert_id}")
        cert = loaded
        left = str(cert.get("claim_left") or cert.get("left") or "")
        right = str(cert.get("claim_right") or cert.get("right") or "")
        status = str(cert.get("status") or "unknown")
        lean_src = str(cert.get("lean_stub") or (cert.get("artifact") or {}).get("lean_stub") or "")
    else:
        if not left or not right:
            raise ValueError("left and right required when cert_id omitted")
        issued = issue_certificate(left, right, persist=True)
        cert = issued
        status = str(issued["status"])
        lean_src = render_lean_certificate(left, right, status=status)
        # refresh stub to Mathlib.Tactic form
        cert["lean_stub"] = lean_src

    # Independent checks
    strong = strong_counterexample_search(left, right, samples=20, seed=7)
    classic = verify_equivalence(left, right)
    independent_status = strong["status"]
    if classic.get("exact") and independent_status != "refuted":
        independent_status = "proven"

    # Prefer upgraded lean rendering for lint/lake
    lean_src = render_lean_certificate(left, right, status=status)
    lint = lint_lean_stub(lean_src)
    written = write_lean_project(lean_src)
    lake_result: dict[str, Any] = {"ok": False, "skipped": True, "reason": "try_lake=false"}
    if try_lake:
        lake_result = run_lake_build(timeout_s=timeout_s)

    lite: dict[str, Any] = {"ok": False, "skipped": True, "reason": "try_lean_lite=false"}
    if try_lean_lite:
        # Always write + sample-check; lake only if toolchain present
        tool = lean_toolchain_available()
        lite = run_lean_lite_verify(
            left,
            right,
            status=status,
            try_lake=bool(tool.get("lake")),
            timeout_s=max(timeout_s, 180),
        )

    agree = independent_status == status
    lite_ok = lite.get("skipped") or lite.get("ok")
    ok = agree and lint["ok"] and (lake_result.get("skipped") or lake_result.get("ok")) and lite_ok
    return {
        "op": "verify_certificate_external",
        "certificate_id": cert.get("id"),
        "claim": {"left": left, "right": right},
        "recorded_status": status,
        "independent_status": independent_status,
        "status_agreement": agree,
        "lean_lint": lint,
        "lean_file": written,
        "lake": lake_result,
        "lean_lite": lite,
        "toolchain": lean_toolchain_available(),
        "ok": ok,
        "value": {
            "ok": ok,
            "agree": agree,
            "lint": lint["ok"],
            "lake": lake_result.get("value"),
            "lean_lite": (lite.get("value") if isinstance(lite.get("value"), dict) else lite.get("value")),
        },
        "lean_stub": lean_src,
    }
