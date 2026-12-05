"""Copy finished training checkpoints between the job's local disk and the mounted storage bucket.

Training writes to local disk: the bucket mount is append-only storage, and the checkpoint writer's renames on it
failed (Errno 13). Finished checkpoints (trainer_state.json present, which Halo publishes last) are copied file by
file with plain writes, trainer_state.json last, so a half-copied checkpoint never looks complete.

  push SRC DST [--every SECONDS --stop-file PATH]   local run dir -> bucket run dir (repeat until the stop file)
  pull SRC DST                                      newest complete bucket checkpoint -> empty local run dir
"""

from __future__ import annotations

import argparse
import pathlib
import shutil
import sys
import time

MARKER = "trainer_state.json"


def complete(ckpt: pathlib.Path) -> bool:
    return (ckpt / MARKER).is_file()


def checkpoints(run: pathlib.Path) -> list[pathlib.Path]:
    found = [p for p in run.glob("checkpoint-*") if p.is_dir() and p.name.split("-")[-1].isdigit()]
    return sorted(found, key=lambda p: int(p.name.split("-")[-1]))


def copy_checkpoint(src: pathlib.Path, dst: pathlib.Path) -> None:
    files = [f for f in src.rglob("*") if f.is_file()]
    files.sort(key=lambda f: f.name == MARKER)          # the completeness marker goes last
    for f in files:
        target = dst / f.relative_to(src)
        if target.is_file() and target.stat().st_size == f.stat().st_size:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.unlink(missing_ok=True)                  # a partial copy from an earlier failed round
        with open(f, "rb") as r, open(target, "wb") as w:
            shutil.copyfileobj(r, w, length=64 << 20)


def push_once(src: pathlib.Path, dst: pathlib.Path) -> None:
    for ckpt in checkpoints(src):
        if complete(ckpt) and not complete(dst / ckpt.name):
            t = time.time()
            copy_checkpoint(ckpt, dst / ckpt.name)
            print(f"[ckpt_sync] pushed {ckpt.name} in {time.time() - t:.0f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["push", "pull"])
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--every", type=int, default=0)
    ap.add_argument("--stop-file", default=None)
    args = ap.parse_args()
    src, dst = pathlib.Path(args.src), pathlib.Path(args.dst)
    if args.cmd == "pull":
        if any(complete(c) for c in checkpoints(dst)):
            print("[ckpt_sync] local run already has a checkpoint: nothing pulled", flush=True)
            return
        done = [c for c in checkpoints(src) if complete(c)] if src.exists() else []
        if not done:
            print("[ckpt_sync] no checkpoint in the bucket: fresh start", flush=True)
            return
        copy_checkpoint(done[-1], dst / done[-1].name)
        print(f"[ckpt_sync] pulled {done[-1].name} to resume from", flush=True)
        return
    while True:
        try:
            push_once(src, dst)
        except OSError as err:                          # a failed copy is retried on the next round
            print(f"[ckpt_sync] push failed, retrying later: {err}", file=sys.stderr, flush=True)
        if not args.every or (args.stop_file and pathlib.Path(args.stop_file).exists()):
            break
        for _ in range(args.every // 10):               # wake early when training ends
            if args.stop_file and pathlib.Path(args.stop_file).exists():
                break
            time.sleep(10)
    push_once(src, dst)                                 # final round after the stop file


if __name__ == "__main__":
    main()
