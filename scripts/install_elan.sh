#!/usr/bin/env bash
# Install elan (Lean version manager) for math_lab lean_lite / optional Mathlib builds.
set -euo pipefail

if command -v lake >/dev/null 2>&1 && command -v lean >/dev/null 2>&1; then
  echo "elan toolchain already present: $(command -v lake)"
  lake --version || true
  exit 0
fi

ELAN_HOME="${ELAN_HOME:-$HOME/.elan}"
echo "Installing elan into $ELAN_HOME …"
curl -sSf https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh \
  | sh -s -- -y --default-toolchain leanprover/lean4:v4.14.0

# shellcheck disable=SC1091
if [[ -f "$ELAN_HOME/env" ]]; then
  # shellcheck source=/dev/null
  source "$ELAN_HOME/env"
fi
export PATH="$ELAN_HOME/bin:$PATH"

echo "lake=$(command -v lake || echo missing)"
echo "lean=$(command -v lean || echo missing)"
lake --version
echo "elan_ok"
