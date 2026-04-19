#!/usr/bin/env python3
"""Import posts CSV into SQLite. 支援兩種模式：

modes:
  direct  - 直接 INSERT 進 SQLite，**不**走 stat 服務（適合產生 baseline 對照組）
  http    - 透過 stat 的 POST /posts 端點匯入（會觸發預計算路徑）

CSV 格式：name,date,content
  date 格式：YYYY-MM-DD
"""

from __future__ import annotations

import argparse
import csv
import re
import sqlite3
import sys
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Import posts.csv into SQLite (direct or via stat HTTP)")
    p.add_argument("--db", default="./data/listenai.db", help="Path to SQLite DB")
    p.add_argument("--csv", default="./posts.csv", help="Path to CSV file")
    p.add_argument("--platform", default="x", help="Platform value")
    p.add_argument("--mode", choices=["direct", "http"], default="direct",
                   help="direct: 直接 INSERT；http: 透過 stat /posts（觸發預計算）")
    p.add_argument("--stat-url", default="http://localhost:8002", help="stat 服務位址（mode=http 才需要）")
    p.add_argument("--batch-size", type=int, default=1000,
                   help="direct 模式 commit batch 大小 (default 1000)")
    p.add_argument("--workers", type=int, default=8, help="http 模式並發 worker 數")
    return p.parse_args()


def ensure_posts_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS posts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            platform TEXT NOT NULL,
            author TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )


def iter_csv(csv_path: Path, platform: str):
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        expected = {"name", "date", "content"}
        if set(reader.fieldnames or []) != expected:
            raise ValueError(
                f"Unexpected CSV headers: {reader.fieldnames}; expected name,date,content"
            )
        for row in reader:
            author = (row.get("name") or "").strip()
            date_str = (row.get("date") or "").strip()
            content = (row.get("content") or "").strip()
            if not author or not content or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date_str):
                continue
            yield {
                "platform": platform,
                "author": author,
                "content": content,
                "created_at": f"{date_str}T00:00:00Z",
            }


def import_direct(db_path: Path, csv_path: Path, platform: str, batch_size: int) -> dict:
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    ensure_posts_table(conn)

    inserted = 0
    t0 = time.perf_counter()
    batch: list[tuple[str, str, str, str]] = []

    for row in iter_csv(csv_path, platform):
        batch.append((row["platform"], row["author"], row["content"], row["created_at"]))
        if len(batch) >= batch_size:
            with conn:
                conn.executemany(
                    "INSERT INTO posts(platform, author, content, created_at) VALUES(?, ?, ?, ?)",
                    batch,
                )
            inserted += len(batch)
            batch.clear()
            if inserted % 100_000 == 0:
                print(f"  direct inserted {inserted:,} ({inserted/(time.perf_counter()-t0):.0f} rps)")

    if batch:
        with conn:
            conn.executemany(
                "INSERT INTO posts(platform, author, content, created_at) VALUES(?, ?, ?, ?)",
                batch,
            )
        inserted += len(batch)

    elapsed = time.perf_counter() - t0
    total = conn.execute("SELECT COUNT(*) FROM posts").fetchone()[0]
    conn.close()
    return {
        "mode": "direct",
        "inserted": inserted,
        "total_posts": total,
        "elapsed_s": round(elapsed, 2),
        "rps": round(inserted / max(elapsed, 1e-6), 1),
    }


def import_http(stat_url: str, csv_path: Path, platform: str, workers: int) -> dict:
    """透過 stat /posts 並行匯入。需要 stat 服務正在執行。"""
    try:
        import requests  # type: ignore
        from concurrent.futures import ThreadPoolExecutor, as_completed
    except ImportError:
        raise RuntimeError("請先 pip install requests")

    session = requests.Session()
    url = stat_url.rstrip("/") + "/posts"

    def post_one(row: dict) -> bool:
        try:
            r = session.post(url, json=row, timeout=10)
            return r.status_code in (200, 201)
        except Exception:
            return False

    inserted = 0
    failed = 0
    t0 = time.perf_counter()
    rows_iter = iter_csv(csv_path, platform)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = []
        for row in rows_iter:
            futures.append(ex.submit(post_one, row))
            if len(futures) >= workers * 8:
                for fut in as_completed(futures):
                    if fut.result():
                        inserted += 1
                    else:
                        failed += 1
                if (inserted + failed) % 5_000 == 0:
                    print(f"  http processed {inserted+failed:,} ({(inserted+failed)/(time.perf_counter()-t0):.0f} rps)")
                futures = []

        for fut in as_completed(futures):
            if fut.result():
                inserted += 1
            else:
                failed += 1

    elapsed = time.perf_counter() - t0
    return {
        "mode": "http",
        "inserted": inserted,
        "failed": failed,
        "elapsed_s": round(elapsed, 2),
        "rps": round((inserted + failed) / max(elapsed, 1e-6), 1),
    }


def main() -> int:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    db_path = (root / args.db).resolve() if not Path(args.db).is_absolute() else Path(args.db)
    csv_path = (root / args.csv).resolve() if not Path(args.csv).is_absolute() else Path(args.csv)

    if not csv_path.exists():
        print(f"Error: CSV not found: {csv_path}", file=sys.stderr)
        return 1

    print(f"[import] mode={args.mode} csv={csv_path}")
    try:
        if args.mode == "direct":
            db_path.parent.mkdir(parents=True, exist_ok=True)
            result = import_direct(db_path, csv_path, args.platform, args.batch_size)
        else:
            result = import_http(args.stat_url, csv_path, args.platform, args.workers)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print({"db": str(db_path), "csv": str(csv_path), **result})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
