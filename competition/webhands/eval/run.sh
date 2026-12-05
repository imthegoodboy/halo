#!/usr/bin/env bash
# WebHands eval entry point.
#   bash eval/run.sh --model <MODEL> --seed <SEED> [--base-url http://localhost:8000/v1] [run.py options]
# Needs: a running vLLM OpenAI-compatible server (see eval/README.md), Python deps from eval/requirements.txt,
# Playwright Chromium. MINIWOB_URL is optional (the pinned MiniWoB++ html is downloaded on first use).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"

if [[ -n "${PYTHON:-}" ]]; then PY="$PYTHON"
elif [[ -x "$ROOT/.venv/bin/python" ]]; then PY="$ROOT/.venv/bin/python"
elif [[ -x "$ROOT/.venv/Scripts/python.exe" ]]; then PY="$ROOT/.venv/Scripts/python.exe"
else PY="$(command -v python3 || command -v python)"; fi

export PYTHONIOENCODING=utf-8
export PYTHONUNBUFFERED=1
# Chromium for MiniWoB (no-op when already installed; system libs: `playwright install --with-deps chromium`)
if [[ "${WEBHANDS_SKIP_PLAYWRIGHT_INSTALL:-0}" != "1" ]]; then
  "$PY" -m playwright install chromium >/dev/null 2>&1 || echo "warning: 'playwright install chromium' failed; MiniWoB may not run" >&2
fi
exec "$PY" -X utf8 "$HERE/run.py" "$@"
