#!/usr/bin/env bash
# Math Creator setup — one venv for API + Cursor MCP. Prefer: ./lab
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

mkdir -p math_lab/certs math_lab/exports math_lab/lean math_lab/lean_lite .cursor

PY_SYS=/opt/homebrew/bin/python3.12
if [[ ! -x "$PY_SYS" ]]; then
  PY_SYS="$(command -v python3.12 || command -v python3)"
fi

VENV="$ROOT/math_lab/.venv"
if [[ ! -x "$VENV/bin/python" ]]; then
  echo "Creating math_lab/.venv …"
  "$PY_SYS" -m venv "$VENV"
fi

PY="$VENV/bin/python"
PIP="$VENV/bin/pip"
echo "Using $PY"

# Install/refresh light math+API deps (no torch).
"$PIP" install -q -U pip
"$PIP" install -q -r "$ROOT/requirements-math.txt"

export PYTHONPATH="$ROOT"
"$PY" - <<'PY'
from server.math_creator.lab_store import ensure_db, db_path
from server.math_creator.lean_check import (
    lean_toolchain_available,
    render_lean_certificate,
    render_lean_lite,
    write_lean_lite_project,
    write_lean_project,
)
from server.math_creator.agent_tools import tool_names
from server.math_creator.mcp_server import mcp

ensure_db()
stub = render_lean_certificate("(x+1)^2", "x^2+2*x+1", status="proven")
write_lean_project(stub)
lite = render_lean_lite("(x+1)^2", "x^2+2*x+1", status="proven")
write_lean_lite_project(lite)
print("lab_db", db_path())
print("tools", len(tool_names()))
print("mcp", mcp.name)
print("lean_toolchain", lean_toolchain_available())
print("setup_ok")
PY

cat > .cursor/mcp.json <<EOF
{
  "mcpServers": {
    "voice-studio-math": {
      "command": "${PY}",
      "args": ["-m", "server.math_creator.mcp_server"],
      "cwd": "${ROOT}",
      "env": {
        "PYTHONPATH": "${ROOT}"
      }
    }
  }
}
EOF

echo ""
echo "Ready. Next:"
echo "  ./lab start     # API on http://127.0.0.1:8787"
echo "  ./lab doctor    # health check"
echo "  ./lab lean      # optional Lean proofs"
echo "  ./lab test      # unit tests + hold-out evals"
echo ""
echo "Cursor MCP → ${PY}"
