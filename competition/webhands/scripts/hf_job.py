"""Run WebHands jobs on Hugging Face Jobs from Halo's competition-branch code.

The public Halo image holds Halo 1.3.0 at /workspace, whose completion-span scan would train only the tool call
and never the reasoning. Training jobs therefore fetch whitecircle/halo at this checkout's base_commit (public, no
token) and run that code, with PYTHONPATH pointing at it.

  check  CPU, minutes: which Halo is imported, then check_train_format.py with the run's own config on the
         published dataset. Nothing is trained.
  smoke  one H200, about an hour: the check, 6 steps with a merged save at step 3, then a resume to step 8 with
         another save, then a test upload of the checkpoint's small files. It exercises everything the full run
         depends on (image, download, load, data prep, attention backend, eval, save, resume, upload) and logs
         the startup time, seconds per step and save time to size the real run.
  train  one H200: the check, the SFT run (resumable: rerun the same command after a crash), then the newest
         checkpoint, a merged servable model, is uploaded to a private model repo.
  eval   one H200 on Halo's vLLM image: eval/judge_eval.sh (the submission's eval command) on --model for each
         --seeds, one vLLM server for all seeds; results to the bucket. --quick runs a small subset (dry run);
         --only-general runs only the general-skills check (GSM8K test, MMLU-Pro).

The committed competition/webhands tree (git archive, LF line endings) is staged in the bucket; the working tree
must be clean. Prints the plan and does nothing unless --go is given.
Usage (from the repo root):
  python competition/webhands/scripts/hf_job.py check|smoke|train [--go]
  python competition/webhands/scripts/hf_job.py eval [--model openai/gpt-oss-20b] [--seeds 0,1,2] [--quick] [--go]
"""

from __future__ import annotations

import argparse
import io
import pathlib
import re
import subprocess
import tarfile
import tempfile

from huggingface_hub import HfApi, Volume, get_token

ROOT = pathlib.Path(__file__).resolve().parents[3]
USER = "nikkuisgoodboy"
BUCKET = f"{USER}/webhands-runs"
DATASET = f"{USER}/webhands-phase1"
MODEL_REPO = f"{USER}/webhands-gptoss-20b"
IMAGE = {"train": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
         "eval": "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"}
CONFIG = "/outputs/code/webhands/configs/gptoss-20b-webhands-lora.yaml"
OUT = {"smoke": "/outputs/smoke2-gptoss-20b-lora", "train": "/outputs/webhands-gptoss-20b-lora"}   # in the bucket
LOCAL = {"smoke": "/tmp/out/smoke", "train": "/tmp/out/webhands-gptoss-20b-lora"}                  # local disk
FLAVOR = {"check": "cpu-upgrade", "smoke": "h200", "train": "h200", "eval": "h200"}
TIMEOUT = {"check": "45m", "smoke": "90m", "train": "12h", "eval": "3h"}
UPLOAD_EXCLUDES = ["optimizer.pt", "rng_state*", "scheduler.pt", "training_args.bin", "resume_adapter*"]
QUICK = "--sites-tasks 12 --m2w-steps 50 --mw-tasks 20 --mw-episodes 1"


def base_commit() -> str:
    text = (ROOT / "competition" / "submission.yaml").read_text(encoding="utf-8")
    m = re.search(r'^base_commit: "([0-9a-f]{40})"$', text, re.M)
    if not m:
        raise SystemExit("competition/submission.yaml has no base_commit")
    return m.group(1)


def fetch_halo(base: str, git: bool) -> list[str]:
    if git:
        return ["git init -q /code",
                "git -C /code remote add origin https://github.com/whitecircle/halo.git",
                f"for i in 1 2 3; do git -C /code fetch -q --depth 1 origin {base} && break; sleep 20; done",
                "git -C /code checkout -q FETCH_HEAD",
                f'[ "$(git -C /code rev-parse HEAD)" = "{base}" ]']
    # the vLLM image may have no git: fetch the commit's tarball with Python
    return ["python3 - <<'PY'\nimport io, tarfile, urllib.request, pathlib\n"
            f"data = urllib.request.urlopen('https://codeload.github.com/whitecircle/halo/tar.gz/{base}', timeout=300).read()\n"
            "with tarfile.open(fileobj=io.BytesIO(data)) as t:\n"
            "    for m in t.getmembers():\n"
            "        m.name = '/'.join(m.name.split('/')[1:])\n"
            "        if m.name:\n"
            "            t.extract(m, '/code')\n"
            "print('Halo checkout in /code')\nPY",
            "test -f /code/jinja-templates/gpt-oss/gpt-oss-harmony.jinja"]


def train_script(mode: str, base: str) -> str:
    s = ["set -euo pipefail",
         'echo "== disks"; df -h / /tmp /outputs || true; free -g || true',
         *fetch_halo(base, git=True),
         "export PYTHONPATH=/code",
         # run from / so the cwd entry on sys.path cannot make the check pass
         "cd / && python -c \"import halo,sys; print('Halo from', halo.__file__); "
         "sys.exit(0 if halo.__file__.startswith('/code/') else 'Halo is not the competition checkout')\"",
         "cd /code",
         "nvidia-smi || true" if mode == "check" else
         "nvidia-smi\npython -c \"import torch; assert torch.cuda.is_available(), 'no GPU'\"",
         f"python /outputs/code/webhands/scripts/check_train_format.py --halo /code --data /data/train.jsonl "
         f"--config {CONFIG}"]
    if mode == "check":
        return "\n".join(s)
    # Checkpoints are written to local disk (renames on the bucket mount failed with Errno 13) and copied to the
    # bucket by ckpt_sync.py as they finish; a restarted job pulls the newest complete one back and resumes.
    bucket_dir, local = OUT[mode], LOCAL[mode]
    sync = "python /outputs/code/webhands/scripts/ckpt_sync.py"
    sft = f"python scripts/training/sft.py {CONFIG} --output_dir={local} --report_to=none --resume_from_checkpoint=true"
    s += [f"mkdir -p {local}",
          f"{sync} pull {bucket_dir} {local}",
          f"rm -f /tmp/train_done; {sync} push {local} {bucket_dir} --every 300 --stop-file /tmp/train_done &",
          "SYNC_PID=$!",
          "trap 'touch /tmp/train_done; wait $SYNC_PID || true' EXIT   # last push even if training fails"]
    if mode == "smoke":
        s += [f"date; {sft} --max_steps=6 --save_steps=3 --eval_steps=3 --logging_steps=1; date",
              "touch /tmp/train_done; wait $SYNC_PID",
              f"test -f {bucket_dir}/checkpoint-6/trainer_state.json   # pushed to the bucket",
              f"rm -rf {local} && mkdir -p {local}   # simulate a lost machine: local disk gone",
              f"{sync} pull {bucket_dir} {local}",
              f"rm -f /tmp/train_done; {sync} push {local} {bucket_dir} --every 300 --stop-file /tmp/train_done &",
              "SYNC_PID=$!",
              f"{sft} --max_steps=8 --save_steps=4 --eval_steps=4 --logging_steps=1 --eval_on_start=false; date"]
    else:
        s.append(sft)
    s += ["touch /tmp/train_done; wait $SYNC_PID; trap - EXIT"]
    excludes = " ".join(f'--exclude "{e}"' for e in UPLOAD_EXCLUDES)
    out = local
    s += [  # no training script makes a final save: the last checkpoint-N is the merged, servable model
        f'LAST="{out}/checkpoint-$(ls {out} | sed -n "s/^checkpoint-//p" | sort -n | tail -1)"',
        # one command per line: under set -e a failure before the last && of a list does not stop the script
        'test -f "$LAST/trainer_state.json"',
        'test -f "$LAST/model.safetensors.index.json"',
        'python -c "import json,sys; g=json.load(open(sys.argv[1])); e=g[\'eos_token_id\']; '
        'assert 200012 in (e if isinstance(e,list) else [e]), \'<|call|> missing from eos\'" '
        '"$LAST/generation_config.json"',
        'du -sh "$LAST"; ls "$LAST"',
        f'hf upload {MODEL_REPO} "$LAST" . --repo-type model {excludes}'
        + (' --include "*.json"' if mode == "smoke" else "")]
    return "\n".join(s)


def eval_script(base: str, model: str, seeds: list[str], quick: bool, only_general: bool = False) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", model) + ("_quick" if quick else "") + ("_general" if only_general else "")
    extra = QUICK if quick else "--time-budget-min 36"
    runs = "\n".join(f'bash competition/webhands/eval/judge_eval.sh --model "{model}" --seed {sd} {extra} || rc=1'
                     for sd in seeds)
    return "\n".join([
        "set -euo pipefail",
        "nvidia-smi",
        *fetch_halo(base, git=False),
        "mkdir -p /code/competition && cp -r /outputs/code/webhands /code/competition/webhands",
        "cd /code",
        "export WEBHANDS_KEEP_VLLM=1   # one vLLM server for every seed",
        *(["export WEBHANDS_SKIP_AGENT=1   # general-skills check only"] if only_general else []),
        "rc=0",
        runs,
        f"mkdir -p /outputs/eval/{slug}",
        f"cp -r /tmp/webhands-eval/results/. /outputs/eval/{slug}/ || true",
        f"cp /tmp/webhands-eval/vllm.log /outputs/eval/{slug}/ || true",
        "exit $rc"])


def stage_code(api: HfApi) -> None:
    """Upload the committed competition/webhands tree (git archive: LF endings, nothing uncommitted)."""
    dirty = subprocess.run(["git", "status", "--porcelain", "competition/webhands"], cwd=ROOT,
                           capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise SystemExit(f"commit competition/webhands first:\n{dirty}")
    tar = subprocess.run(["git", "archive", "--format=tar", "HEAD", "competition/webhands"], cwd=ROOT,
                         capture_output=True, check=True).stdout
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(fileobj=io.BytesIO(tar)) as t:
            t.extractall(tmp)
        api.sync_bucket(str(pathlib.Path(tmp) / "competition" / "webhands"), f"hf://buckets/{BUCKET}/code/webhands",
                        delete=True, quiet=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check", "smoke", "train", "eval"])
    ap.add_argument("--model", default="openai/gpt-oss-20b", help="eval: the model to score")
    ap.add_argument("--seeds", default="0,1,2", help="eval: comma-separated seeds")
    ap.add_argument("--quick", action="store_true", help="eval: small subset (dry run)")
    ap.add_argument("--only-general", action="store_true", help="eval: only the general-skills check")
    ap.add_argument("--go", action="store_true", help="stage the code, create the bucket and repo, submit the job")
    args = ap.parse_args()
    base = base_commit()
    if args.mode == "eval":
        image = IMAGE["eval"]
        script = eval_script(base, args.model, [s.strip() for s in args.seeds.split(",") if s.strip()], args.quick,
                             args.only_general)
    else:
        image = IMAGE["train"]
        script = train_script(args.mode, base)
    print(f"mode {args.mode} | flavor {FLAVOR[args.mode]} | timeout {TIMEOUT[args.mode]} | image {image}")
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
    stage_code(api)
    if args.mode in ("smoke", "train"):
        api.create_repo(MODEL_REPO, repo_type="model", private=True, exist_ok=True)
    job = api.run_job(
        image=image,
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
