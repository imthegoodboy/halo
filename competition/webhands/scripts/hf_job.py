"""Run the WebHands format check or the LoRA SFT on Hugging Face Jobs, from Halo's competition-branch code.

The public Halo image holds Halo 1.3.0 at /workspace, whose completion-span scan would train only the tool call
and never the reasoning. The job therefore fetches whitecircle/halo at this checkout's base_commit (public, no
token) and runs that code, with PYTHONPATH pointing at it.

  check  CPU flavor, minutes: which Halo is imported, then check_train_format.py with the run's own config on
         the published dataset. Nothing is trained.
  train  one H200: the same check (the job stops if it fails), the SFT run, then the merged model is uploaded
         to a private model repo.

Prints the plan and does nothing unless --go is given.
Usage (from the repo root): python competition/webhands/scripts/hf_job.py check|train [--go]
"""

from __future__ import annotations

import argparse
import pathlib
import re

from huggingface_hub import HfApi, Volume, get_token

ROOT = pathlib.Path(__file__).resolve().parents[3]
WEBHANDS = ROOT / "competition" / "webhands"
USER = "nikkuisgoodboy"
BUCKET = f"{USER}/webhands-runs"
DATASET = f"{USER}/webhands-phase1"
MODEL_REPO = f"{USER}/webhands-gptoss-20b"
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
CONFIG = "/outputs/code/webhands/configs/gptoss-20b-webhands-lora.yaml"
OUTPUT_DIR = "/outputs/webhands-gptoss-20b-lora"
FLAVOR = {"check": "cpu-upgrade", "train": "h200"}
TIMEOUT = {"check": "45m", "train": "16h"}


def base_commit() -> str:
    text = (ROOT / "competition" / "submission.yaml").read_text(encoding="utf-8")
    m = re.search(r'^base_commit: "([0-9a-f]{40})"$', text, re.M)
    if not m:
        raise SystemExit("competition/submission.yaml has no base_commit")
    return m.group(1)


def job_script(mode: str, base: str) -> str:
    steps = [
        "set -euo pipefail",
        f"git init -q /code && git -C /code remote add origin https://github.com/whitecircle/halo.git",
        f"git -C /code fetch -q --depth 1 origin {base} && git -C /code checkout -q FETCH_HEAD",
        "cd /code && export PYTHONPATH=/code",
        "python -c \"import halo; print('Halo imported from', halo.__file__)\"",
        "python - <<'PY'\nimport halo, sys\nsys.exit(0 if halo.__file__.startswith('/code/') else 'Halo is not the competition checkout')\nPY",
        "nvidia-smi || true",
        # the format check: trained tokens of real rows under the run's own config
        f"python /outputs/code/webhands/scripts/check_train_format.py --halo /code --data /data/train.jsonl "
        f"--config {CONFIG}",
    ]
    if mode == "train":
        steps += [
            f"python scripts/training/sft.py {CONFIG} --output_dir={OUTPUT_DIR} --report_to=none",
            f"hf upload {MODEL_REPO} {OUTPUT_DIR} . --repo-type model --exclude 'checkpoint-*/*'",
        ]
    return "\n".join(steps)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check", "train"])
    ap.add_argument("--go", action="store_true", help="create the bucket and repo, upload the code, submit the job")
    args = ap.parse_args()
    base = base_commit()
    script = job_script(args.mode, base)
    print(f"mode {args.mode} | flavor {FLAVOR[args.mode]} | timeout {TIMEOUT[args.mode]} | image {IMAGE}")
    print(f"Halo code: whitecircle/halo @ {base}")
    print(f"mounts: bucket {BUCKET} -> /outputs, dataset {DATASET} -> /data (read-only)")
    print("--- job script ---\n" + script + "\n------------------")
    if not args.go:
        print("plan only: nothing created or started (add --go to submit)")
        return
    token = get_token()
    if not token:
        raise SystemExit("not logged in to Hugging Face: run `hf auth login`")
    api = HfApi()
    api.create_bucket(BUCKET, private=True, exist_ok=True)
    api.sync_bucket(str(WEBHANDS), f"hf://buckets/{BUCKET}/code/webhands",
                    include=["configs/*", "scripts/check_train_format.py"], quiet=True)
    if args.mode == "train":
        api.create_repo(MODEL_REPO, repo_type="model", private=True, exist_ok=True)
    job = api.run_job(
        image=IMAGE,
        command=["bash", "-c", script],
        flavor=FLAVOR[args.mode],
        timeout=TIMEOUT[args.mode],
        name=f"webhands-{args.mode}",
        env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": "/outputs/hf"},
        secrets={"HF_TOKEN": token},
        volumes=[Volume(type="bucket", source=BUCKET, mount_path="/outputs"),
                 Volume(type="dataset", source=DATASET, mount_path="/data", read_only=True)],
    )
    print(f"submitted job {job.id}: {job.url}")


if __name__ == "__main__":
    main()
