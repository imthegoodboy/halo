"""Fetch the raw public data the converters need (resumable).

  gobrowse : json column only of every apurvaga/go-browse-wa-raw shard (range reads; the PNG column is skipped)
  mind2web : remaining osunlp/Mind2Web train shards (never the test split)

Usage: python scripts/fetch_public_raw.py gobrowse|mind2web [--workers 8]
"""

from __future__ import annotations

import argparse
import pathlib
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

RAW = pathlib.Path(__file__).resolve().parents[1] / "data" / "public" / "raw"


def gobrowse(workers: int) -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, HfFileSystem
    out = RAW / "gobrowse" / "go-browse-wa-raw-json"
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(f.path for f in HfApi().list_repo_tree("apurvaga/go-browse-wa-raw", repo_type="dataset",
                                                           recursive=True) if f.path.endswith(".parquet"))

    def one(path: str) -> str:
        dst = out / pathlib.Path(path).name
        if dst.exists():
            return f"skip {dst.name}"
        fs = HfFileSystem()
        for attempt in range(4):
            try:
                t = time.time()
                with fs.open(f"datasets/apurvaga/go-browse-wa-raw/{path}", block_size=4 * 1024 * 1024) as fh:
                    tab = pq.ParquetFile(fh).read(columns=["__key__", "json"])
                tmp = dst.with_suffix(".tmp")
                pq.write_table(tab, tmp, compression="zstd")
                tmp.replace(dst)
                return f"ok {dst.name} {tab.num_rows} rows {time.time() - t:.0f}s"
            except Exception as err:  # network hiccup -> retry
                last = err
                time.sleep(5 * (attempt + 1))
        return f"FAILED {path}: {last}"

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(one, p) for p in files]
        for i, f in enumerate(as_completed(futs), 1):
            print(f"[{i}/{len(files)}] {f.result()}", flush=True)


def mind2web(workers: int) -> None:
    from huggingface_hub import HfApi, hf_hub_download
    files = sorted(f.path for f in HfApi().list_repo_tree("osunlp/Mind2Web", repo_type="dataset", recursive=True)
                   if f.path.startswith("data/train/") and f.path.endswith(".json"))

    def one(path: str) -> str:
        dst = RAW / "mind2web" / path
        if dst.exists():
            return f"skip {path}"
        hf_hub_download("osunlp/Mind2Web", path, repo_type="dataset", local_dir=RAW / "mind2web")
        return f"ok {path}"

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for f in as_completed([ex.submit(one, p) for p in files]):
            print(f.result(), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["gobrowse", "mind2web"])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    (gobrowse if a.what == "gobrowse" else mind2web)(a.workers)
