"""Run the WebHands format check, a GPU smoke test or the LoRA SFT on Hugging Face Jobs, from Halo's
competition-branch code.

The public Halo image holds Halo 1.3.0 at /workspace, whose completion-span scan would train only the tool call
and never the reasoning. The job therefore fetches whitecircle/halo at this checkout's base_commit (public, no
token) and runs that code, with PYTHONPATH pointing at it.

  check  CPU, minutes: which Halo is imported, then check_train_format.py with the run's own config on the
         published dataset. Nothing is trained.
  smoke  one H200, about an hour: the check, 6 steps with a merged save at step 3, then a resume to step 8 with
         another save, then a test upload of the checkpoint's small files. It exercises everything the full run
         depends on (image, download, load, data prep, attention backend, eval, save, resume, upload) and logs
         the startup time, seconds per step and save time to size the real run.
  train  one H200: the check, the SFT run (resumable: rerun the same command after a crash), then the newest
         checkpoint, a merged servable model, is uploaded to a private model repo.

Prints the plan and does nothing unless --go is given.
Usage (from the repo root): python competition/webhands/scripts/hf_job.py check|smoke|train [--go]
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
OUT = {"smoke": "/outputs/smoke-gptoss-20b-lora", "train": "/outputs/webhands-gptoss-20b-lora"}
FLAVOR = {"check": "cpu-upgrade", "smoke": "h200", "train": "h200"}
TIMEOUT = {"check": "45m", "smoke": "90m", "train": "12h"}
UPLOAD_EXCLUDES = ["optimizer.pt", "rng_state*", "scheduler.pt", "training_args.bin", "resume_adapter*"]


def base_commit() -> str:
    text = (ROOT / "competition" / "submission.yaml").read_text(encoding="utf-8")
    m = re.search(r'^base_commit: "([0-9a-f]{40})"$', text, re.M)
    if not m:
        raise SystemExit("competition/submission.yaml has no base_commit")
    return m.group(1)


def job_script(mode: str, base: str) -> str:
    s = [
        "set -euo pipefail",
        'echo "== disks"; df -h / /tmp /outputs || true; free -g || true',
        "git init -q /code",
        "git -C /code remote add origin https://github.com/whitecircle/halo.git",
        f"for i in 1 2 3; do git -C /code fetch -q --depth 1 origin {base} && break; sleep 20; done",
        "git -C /code checkout -q FETCH_HEAD",
        f'[ "$(git -C /code rev-parse HEAD)" = "{base}" ]',
        "export PYTHONPATH=/code",
        # run from / so the cwd entry on sys.path cannot make the check pass
        "cd / && python -c \"import halo,sys; print('Halo from', halo.__file__); "
        "sys.exit(0 if halo.__file__.startswith('/code/') else 'Halo is not the competition checkout')\"",
        "cd /code",
        "nvidia-smi || true" if mode == "check" else
        "nvidia-smi\npython -c \"import torch; assert torch.cuda.is_available(), 'no GPU'\"",
        f"python /outputs/code/webhands/scripts/check_train_format.py --halo /code --data /data/train.jsonl "
        f"--config {CONFIG}",
    ]
    if mode == "check":
        return "\n".join(s)
    out = OUT[mode]
    sft = f"python scripts/training/sft.py {CONFIG} --output_dir={out} --report_to=none --resume_from_checkpoint=true"
    if mode == "smoke":
        s += [f"rm -rf {out}",
              f"date; {sft} --max_steps=6 --save_steps=3 --eval_steps=3 --logging_steps=1; date",
              f"{sft} --max_steps=8 --save_steps=4 --eval_steps=4 --logging_steps=1 --eval_on_start=false; date"]   # resume test
    else:
        s.append(sft)
    excludes = " ".join(f'--exclude "{e}"' for e in UPLOAD_EXCLUDES)
    s += [
        # no training script makes a final save: the last checkpoint-N is the merged, servable model
        f'LAST="{out}/checkpoint-$(ls {out} | sed -n "s/^checkpoint-//p" | sort -n | tail -1)"',
        # one command per line: under set -e a failure before the last && of a list does not stop the script
        'test -f "$LAST/trainer_state.json"',
        'test -f "$LAST/model.safetensors.index.json"',
        'python -c "import json,sys; g=json.load(open(sys.argv[1])); e=g[\'eos_token_id\']; '
        'assert 200012 in (e if isinstance(e,list) else [e]), \'<|call|> missing from eos\'" '
        '"$LAST/generation_config.json"',
        'du -sh "$LAST"; ls "$LAST"',
        f'hf upload {MODEL_REPO} "$LAST" . --repo-type model {excludes}'
        + (' --include "*.json"' if mode == "smoke" else ""),
    ]
    return "\n".join(s)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check", "smoke", "train"])
    ap.add_argument("--go", action="store_true", help="create the bucket and repo, upload the code, submit the job")
    args = ap.parse_args()
    base = base_commit()
    script = job_script(args.mode, base)
    print(f"mode {args.mode} | flavor {FLAVOR[args.mode]} | timeout {TIMEOUT[args.mode]} | image {IMAGE}")
    print(f"Halo code: whitecircle/halo @ {base}")
    print(f"mounts: bucket {BUCKET} -> /outputs, dataset {DATASET} -> /data (read-only); caches on local disk")
    print("--- job script ---\n" + script + "\n------------------")
    if not args.go:
        print("plan only: nothing created or started (add --go to submit)")
        return
    token = get_token()
    if not token:
        raise SystemExit("not logged in to Hugging Face: run `hf auth login`")
    api = HfApi()
    api.create_bucket(BUCKET, private=True, exist_ok=True)
    if not api.bucket_info(BUCKET).private:
        raise SystemExit(f"bucket {BUCKET} is public: make it private first")
    api.sync_bucket(str(WEBHANDS), f"hf://buckets/{BUCKET}/code/webhands",
                    include=["configs/*", "scripts/check_train_format.py"], quiet=True)
    if args.mode != "check":
        api.create_repo(MODEL_REPO, repo_type="model", private=True, exist_ok=True)
    job = api.run_job(
        image=IMAGE,
        command=["bash", "-c", script],
        flavor=FLAVOR[args.mode],
        timeout=TIMEOUT[args.mode],
        name=f"webhands-{args.mode}",
        env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": "/tmp/hf"},
        secrets={"HF_TOKEN": token},
        volumes=[Volume(type="bucket", source=BUCKET, mount_path="/outputs"),
                 Volume(type="dataset", source=DATASET, mount_path="/data", read_only=True)],
    )
    print(f"submitted job {job.id}: {job.url}")


if __name__ == "__main__":
    main()
