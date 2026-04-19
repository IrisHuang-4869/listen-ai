#!/usr/bin/env python3
"""對比「未優化（main 分支舊 stat）」與「優化（feature/precomputed-storage 新 stat）」
在不同資料規模下的 dashboard 查詢延遲與 DB 大小。

使用前：
  1. 已用 generate_large_dataset.py 產生 data/posts_<size>.csv
  2. 已 build 兩份 stat 二進位（路徑由 --old-bin / --new-bin 指定）

流程（對每個 (binary, size) pair）：
  a. 重建乾淨 DB
  b. 以 import_posts.py --mode direct 灌入 raw posts
  c. 啟動 binary（new 會自動 backfill；old 不變）
  d. 跑 N 次 /stats 查詢取中位數
  e. 記錄 DB 檔案大小、ingest 時間、查詢延遲
  f. 結束 binary

輸出：benchmark-results/storage-comparison.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

import urllib.request

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "benchmark-results"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--old-bin", required=True, help="舊 stat 二進位（main 分支）")
    p.add_argument("--new-bin", required=True, help="新 stat 二進位（本分支）")
    p.add_argument("--sizes", nargs="+", default=["5k", "100k", "500k", "1m"],
                   help="要測的 dataset size 標籤；對應檔案 data/posts_<size>.csv")
    p.add_argument("--port", type=int, default=18002, help="stat 服務測試 port")
    p.add_argument("--queries", type=int, default=5, help="每組查詢重複次數（取中位數）")
    p.add_argument("--out", default=str(RESULTS_DIR / "storage-comparison.csv"))
    return p.parse_args()


def free_port(port: int) -> None:
    """確保測試 port 沒有遺留 process 在用。"""
    try:
        out = subprocess.run(["lsof", "-ti", f":{port}"], capture_output=True, text=True)
        for pid in out.stdout.strip().splitlines():
            subprocess.run(["kill", "-9", pid], capture_output=True)
    except Exception:
        pass


def wait_health(port: int, timeout: float = 30.0, require_ready: bool = False) -> bool:
    """等到 /health 回 200。若 require_ready，還需等 ready=true（new stat 用於 backfill）。"""
    deadline = time.time() + timeout
    last_log = 0.0
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://localhost:{port}/health", timeout=2) as resp:
                if resp.status == 200:
                    if not require_ready:
                        return True
                    body = json.loads(resp.read().decode("utf-8"))
                    if body.get("ready", True):
                        return True
                    now = time.time()
                    if now - last_log > 10:
                        last_log = now
                        bf = body.get("backfill", {})
                        print(f"    waiting backfill... running={bf.get('running')} done={bf.get('done')}")
        except Exception:
            pass
        time.sleep(0.5)
    return False


def http_post(url: str, body: dict, timeout: float = 60.0) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
        return resp.status, payload


def import_direct(db_path: Path, csv_path: Path) -> float:
    """呼叫 import_posts.py --mode direct，回傳 ingest 秒數。"""
    if db_path.exists():
        db_path.unlink()
    # 同時刪除 wal/shm
    for ext in ("-wal", "-shm"):
        p = db_path.with_name(db_path.name + ext)
        if p.exists():
            p.unlink()

    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, str(DATA_DIR / "import_posts.py"),
         "--db", str(db_path), "--csv", str(csv_path), "--mode", "direct",
         "--batch-size", "5000"],
        capture_output=True, text=True
    )
    if proc.returncode != 0:
        raise RuntimeError(f"import_posts failed:\n{proc.stderr}")
    return time.perf_counter() - t0


def start_stat(binary: Path, db_path: Path, port: int, log_path: Path) -> subprocess.Popen:
    free_port(port)
    env = dict(os.environ)
    env["STAT_PORT"] = str(port)
    env["SQLITE_PATH"] = str(db_path)
    log_f = open(log_path, "w")
    proc = subprocess.Popen(
        [str(binary)],
        env=env,
        stdout=log_f,
        stderr=subprocess.STDOUT,
    )
    return proc


def stop_stat(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def time_query(url: str, body: dict, repeats: int) -> float:
    """回傳中位數延遲（毫秒）。第一次當 warmup 不計入。"""
    # warmup
    try:
        http_post(url, body, timeout=120)
    except Exception:
        pass
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        try:
            http_post(url, body, timeout=120)
            samples.append((time.perf_counter() - t0) * 1000)
        except Exception as e:
            samples.append(float("inf"))
            print(f"    query error: {e}")
    return statistics.median(samples)


QUERY_SCENARIOS = [
    # (label, body)
    ("dashboard_no_filter_30d", {
        "from_date": "2026-03-20", "to_date": "2026-04-19",
        "post_limit": 500, "example_limit": 5,
    }),
    ("dashboard_no_filter_full", {
        "from_date": "2024-01-01", "to_date": "2026-04-19",
        "post_limit": 500, "example_limit": 5,
    }),
    ("dashboard_kw_30d", {
        "from_date": "2026-03-20", "to_date": "2026-04-19",
        "include_keywords": ["今天", "工程"],
        "post_limit": 500, "example_limit": 5,
    }),
    ("dashboard_kw_full", {
        "from_date": "2024-01-01", "to_date": "2026-04-19",
        "include_keywords": ["今天", "工程"],
        "post_limit": 500, "example_limit": 5,
    }),
]


def db_size_mb(db_path: Path) -> float:
    total = 0
    for ext in ("", "-wal", "-shm"):
        p = db_path.with_name(db_path.name + ext)
        if p.exists():
            total += p.stat().st_size
    return total / (1024 * 1024)


def run_benchmark(binary: Path, label: str, csv_path: Path, port: int, queries: int) -> dict:
    db_path = Path("/tmp") / f"bench_{label}_{csv_path.stem}.db"
    log_path = RESULTS_DIR / f"stat-{label}-{csv_path.stem}.log"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n[bench] {label}: ingest from {csv_path.name}")
    ingest_s = import_direct(db_path, csv_path)
    raw_size = db_size_mb(db_path)
    print(f"  ingest done in {ingest_s:.1f}s, raw db = {raw_size:.1f} MB")

    print(f"  starting {binary.name} on :{port}")
    proc = start_stat(binary, db_path, port, log_path)

    require_ready = label == "new"
    try:
        if not wait_health(port, timeout=3600, require_ready=require_ready):
            raise RuntimeError(f"stat ({label}) did not become ready; see {log_path}")

        # new 版啟動時會 auto-backfill，此處 db 大小已包含預計算結構
        post_backfill_size = db_size_mb(db_path)

        url = f"http://localhost:{port}/stats"
        results = {}
        for scenario, body in QUERY_SCENARIOS:
            ms = time_query(url, body, queries)
            results[scenario] = round(ms, 2)
            print(f"  {scenario:30s}  {ms:8.1f} ms")

        return {
            "binary": label,
            "dataset": csv_path.stem,
            "ingest_s": round(ingest_s, 2),
            "raw_db_mb": round(raw_size, 2),
            "post_backfill_db_mb": round(post_backfill_size, 2),
            **results,
        }
    finally:
        stop_stat(proc)
        # 清理 wal/shm 但保留 .db 供檢查
        for ext in ("-wal", "-shm"):
            p = db_path.with_name(db_path.name + ext)
            if p.exists():
                p.unlink()


def main() -> int:
    args = parse_args()
    old_bin = Path(args.old_bin).resolve()
    new_bin = Path(args.new_bin).resolve()
    if not old_bin.exists() or not new_bin.exists():
        print(f"binaries missing: old={old_bin.exists()} new={new_bin.exists()}", file=sys.stderr)
        return 1

    rows: list[dict] = []
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def flush():
        if not rows:
            return
        keys = list(rows[0].keys())
        all_keys = set(keys)
        for r in rows:
            all_keys.update(r.keys())
        keys = keys + [k for k in all_keys if k not in keys]
        with out_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow(r)

    for size in args.sizes:
        csv_path = DATA_DIR / f"posts_{size}.csv"
        if not csv_path.exists():
            print(f"skip {size}: {csv_path} not found")
            continue
        for label, binary in [("old", old_bin), ("new", new_bin)]:
            try:
                rows.append(run_benchmark(binary, label, csv_path, args.port, args.queries))
            except Exception as exc:
                print(f"ERROR {label} {size}: {exc}")
                rows.append({"binary": label, "dataset": csv_path.stem, "error": str(exc)})
            flush()  # 每做完一組就寫一次，中途失敗也不會失去先前結果

    flush()
    print(f"\n[bench] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
