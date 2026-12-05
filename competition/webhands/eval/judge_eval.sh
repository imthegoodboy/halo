#!/usr/bin/env bash
# One-command WebHands eval (the submission's eval_command). Scores one model at one seed on the practice sites,
# Mind2Web offline (test splits) and MiniWoB++, and exits non-zero if any benchmark is skipped or incomplete.
#
#   bash competition/webhands/eval/judge_eval.sh --model <hf_id> --seed <N> [run.py options]
#
# Image: public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 on one H200. Uses VLLM_SERVER_URL when it is set;
# otherwise it starts vLLM on the model itself (harmony template + Halo's gpt-oss parser plugins, the same flags
# for the base model and the fine-tuned one). Installs pinned packages and Chromium, rebuilds the practice-site
# test tasks, downloads the Mind2Web test splits, and writes everything under $WEBHANDS_WORK (default
# /tmp/webhands-eval), outside the repository.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"       # competition/webhands/eval
WEB="$(dirname "$HERE")"                                      # competition/webhands
REPO="$(cd "$WEB/../.." && pwd)"                              # Halo checkout (jinja-templates/)
WORK="${WEBHANDS_WORK:-/tmp/webhands-eval}"
mkdir -p "$WORK"

MODEL=""; SEED=""
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
  case "${args[$i]}" in
    --model) MODEL="${args[$((i + 1))]}" ;;
    --seed) SEED="${args[$((i + 1))]}" ;;
  esac
done
[ -n "$MODEL" ] && [ -n "$SEED" ] || { echo "usage: judge_eval.sh --model <hf_id> --seed <N> [run.py options]" >&2; exit 2; }

# 1. pinned Python packages in their own environment (the vLLM image's packages stay untouched)
PY="$WORK/venv/bin/python"
if [ ! -x "$PY" ]; then
  python3 -m venv "$WORK/venv"
fi
"$PY" -m pip install -q --disable-pip-version-check -r "$HERE/requirements.txt"
if [ "${WEBHANDS_SKIP_AGENT:-0}" != "1" ]; then   # browser and benchmark data: agent eval only
if ! "$PY" -m playwright install --with-deps chromium; then
  # playwright 1.44 (pinned by browsergym) asks for Ubuntu 22.04 package names; the vLLM image is Ubuntu 24.04,
  # where several libraries carry a t64 suffix. Install Chromium's libraries directly, then the browser alone.
  echo "playwright --with-deps failed: installing Chromium's libraries with apt" >&2
  apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
    libnss3 libnspr4 libdbus-1-3 libdrm2 libgbm1 libxkbcommon0 libxcomposite1 libxdamage1 libxfixes3 \
    libxrandr2 libx11-6 libxcb1 libxext6 libpango-1.0-0 libcairo2 fonts-liberation \
    libasound2t64 libatk1.0-0t64 libatk-bridge2.0-0t64 libcups2t64 libatspi2.0-0t64 libglib2.0-0t64
  "$PY" -m playwright install chromium
fi
# prove Chromium starts before anything is scored
"$PY" - <<'PY'
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page()
    page.goto("about:blank")
    browser.close()
print("Chromium launches")
PY

# 2. practice-site test tasks (deterministic) and Mind2Web test splits (public zip, password from its card)
export WEBHANDS_TEST_TASKS="$WORK/test_tasks.jsonl"
if [ ! -s "$WEBHANDS_TEST_TASKS" ]; then
  (cd "$WEB" && PYTHONPATH="$WEB" "$PY" -m webhands.gen.splits --out "$WORK")
fi
M2W="$WORK/mind2web"
if [ ! -d "$M2W/test" ]; then
  "$PY" - "$M2W" <<'PY'
import sys, zipfile, pathlib
from huggingface_hub import hf_hub_download
dest = pathlib.Path(sys.argv[1]); dest.mkdir(parents=True, exist_ok=True)
z = hf_hub_download("osunlp/Mind2Web", "test.zip", repo_type="dataset", local_dir=str(dest))
with zipfile.ZipFile(z) as f:
    f.extractall(dest / "test", pwd=b"mind2web")
print("Mind2Web test splits in", dest / "test")
PY
fi
fi

# 3. the model server (reused when one already answers on :8000, e.g. an earlier seed with WEBHANDS_KEEP_VLLM=1)
if [ -z "${VLLM_SERVER_URL:-}" ] && python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=5)" 2>/dev/null; then
  export VLLM_SERVER_URL="http://localhost:8000"
fi
if [ -z "${VLLM_SERVER_URL:-}" ]; then
  vllm serve "$MODEL" --served-model-name "$MODEL" --port 8000 \
    --chat-template "$REPO/jinja-templates/gpt-oss/gpt-oss-harmony.jinja" \
    --enable-auto-tool-choice \
    --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py --tool-call-parser gpt_oss_text \
    --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss \
    --max-model-len 32768 --gpu-memory-utilization 0.90 --enable-prefix-caching \
    > "$WORK/vllm.log" 2>&1 &
  VLLM_PID=$!
  [ "${WEBHANDS_KEEP_VLLM:-0}" = "1" ] || trap 'kill $VLLM_PID 2>/dev/null || true' EXIT
  export VLLM_SERVER_URL="http://localhost:8000"
  for _ in $(seq 1 240); do
    if python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=5)" 2>/dev/null; then
      break
    fi
    kill -0 "$VLLM_PID" 2>/dev/null || { tail -50 "$WORK/vllm.log"; echo "vLLM exited" >&2; exit 1; }
    sleep 5
  done
fi

# 4. the web-agent eval, then fail on any skipped or incomplete benchmark (WEBHANDS_SKIP_AGENT=1 skips it)
OUT="$WORK/results"
if [ "${WEBHANDS_SKIP_AGENT:-0}" != "1" ]; then
PYTHON="$PY" WEBHANDS_SKIP_PLAYWRIGHT_INSTALL=1 bash "$HERE/run.sh" "$@" --m2w-dir "$M2W/test" --out "$OUT"
"$PY" - "$OUT" "$MODEL" "$SEED" <<'PY'
import json, re, sys, pathlib
out, model, seed = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
slug = re.sub(r"[^A-Za-z0-9._-]+", "_", model)
files = sorted(out.glob(f"*seed{seed}.json"), key=lambda p: p.stat().st_mtime)
if not files:
    sys.exit(f"no result file for seed {seed} in {out}")
res = json.loads(files[-1].read_text(encoding="utf-8"))
bad = []
for name, s in (res.get("benchmarks") or {}).items():
    if s.get("error") or s.get("skipped"):
        bad.append(f"{name}: {s.get('error') or s.get('skipped')}")
    elif s.get("complete") is False or any(isinstance(v, dict) and v.get("complete") is False for v in s.values()):
        bad.append(f"{name}: incomplete (time budget hit)")
print("results:", files[-1])
if bad:
    sys.exit("eval not complete: " + "; ".join(bad))
PY
fi

# 5. general skills (GSM8K test, MMLU-Pro): web training must not cost them (WEBHANDS_SKIP_GENERAL=1 skips it)
if [ "${WEBHANDS_SKIP_GENERAL:-0}" != "1" ]; then
  "$PY" "$HERE/general.py" --model "$MODEL" --seed "$SEED" --out "$OUT"
fi
