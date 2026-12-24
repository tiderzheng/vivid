#!/usr/bin/env bash
# Build the Vivid Web UI (Vite + React SPA) from web/ into app/web_ui_dist/.
# Usage: scripts/build_web_ui.sh [--install] [--check-only]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WEB_DIR="$REPO_ROOT/web"
DIST_INDEX="$REPO_ROOT/app/web_ui_dist/index.html"

if [[ ! -d "$WEB_DIR" ]]; then
  echo "Frontend source directory not found: $WEB_DIR" >&2
  exit 1
fi

if [[ "${1:-}" == "--check-only" ]]; then
  if [[ ! -f "$DIST_INDEX" ]]; then
    echo "Built SPA not found at $DIST_INDEX. Run scripts/build_web_ui.sh first." >&2
    exit 1
  fi
  echo "Built SPA present: $DIST_INDEX"
  exit 0
fi

if ! command -v node >/dev/null 2>&1; then
  echo "Node.js (>=18) is required to build the frontend. Install Node.js 18+ or use a prebuilt release; the legacy UI stays available at /legacy without a build." >&2
  exit 1
fi
echo "Node $(node --version)"

cd "$WEB_DIR"
if [[ "${1:-}" == "--install" || ! -d node_modules ]]; then
  if [[ -f package-lock.json ]]; then
    npm ci --no-audit --no-fund
  else
    npm install --no-audit --no-fund
  fi
fi
npm run build

if [[ ! -f "$DIST_INDEX" ]]; then
  echo "Frontend build finished but $DIST_INDEX is missing." >&2
  exit 1
fi
echo "Built SPA: $DIST_INDEX"
echo "Serve it with: .venv/bin/python -m uvicorn app.web:app --host 127.0.0.1 --port 8765"
