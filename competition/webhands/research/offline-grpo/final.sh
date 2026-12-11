#!/usr/bin/env bash
set -euo pipefail
# Run inside the pinned Halo image. Pass the frozen inputs directory, an empty
# output directory, and A, B, or both for the matched research comparison.
here="$(cd "$(dirname "$0")" && pwd)"
: "${HALO_DIR:?Set HALO_DIR to the clean Halo competition checkout}"
cd "$HALO_DIR"
test "$(git rev-parse HEAD)" = b33183caa566f75af85d7d9d71b53f28ac91bd47
export PYTHONPATH="$HALO_DIR${PYTHONPATH:+:$PYTHONPATH}"
exec "$(command -v python3)" -u "$here/final.py" "$@"
