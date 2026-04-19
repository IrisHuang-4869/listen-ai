#!/usr/bin/env python3
"""從 data/posts.csv 模板擴展到指定規模（5K / 100K / 500K / 1M）。

對 author / date / content 做輕度變形（不改變語義）：
  - 從原本的 author 池隨機抽
  - 在 [from_date, to_date] 範圍內隨機分配日期
  - 30% 機率在句尾追加標點 / emoji
  - 10% 機率交換相鄰短句

輸出與 import_posts.py 相容的 CSV：name,date,content
"""

from __future__ import annotations

import argparse
import csv
import random
import re
from datetime import date, timedelta
from pathlib import Path

EMOJIS = ["", "", "", " 😀", " 🙌", " 🔥", " 💯", " 😅", " 😭", " ✨", " ❤️", " 🥲"]
TAILS = ["", "", "", "！", "...", "!!", "~", " (´∀`)"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Expand posts.csv to N rows")
    p.add_argument("--input", default="./posts.csv", help="模板 CSV (default: ./posts.csv)")
    p.add_argument("--output", required=True, help="輸出 CSV 路徑")
    p.add_argument("--n", type=int, required=True, help="目標筆數")
    p.add_argument("--from-date", default="2024-01-01", help="起始日期 (YYYY-MM-DD)")
    p.add_argument("--to-date", default="2026-04-19", help="結束日期 (YYYY-MM-DD)")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def parse_date(s: str) -> date:
    y, m, d = s.split("-")
    return date(int(y), int(m), int(d))


def random_date(start: date, end: date, rng: random.Random) -> str:
    delta = (end - start).days
    return (start + timedelta(days=rng.randint(0, delta))).isoformat()


def perturb_content(text: str, rng: random.Random) -> str:
    out = text.strip()

    if rng.random() < 0.3:
        out += rng.choice(TAILS)
    if rng.random() < 0.3:
        out += rng.choice(EMOJIS)

    if rng.random() < 0.10:
        # 隨機交換兩個短句（用「。！？」斷句）
        parts = re.split(r"([。！？!?])", out)
        # parts: ["sentA", "。", "sentB", "！", "sentC", ...]
        sentences = []
        i = 0
        while i < len(parts):
            chunk = parts[i]
            if i + 1 < len(parts) and parts[i + 1] in "。！？!?":
                chunk += parts[i + 1]
                i += 2
            else:
                i += 1
            if chunk.strip():
                sentences.append(chunk)
        if len(sentences) >= 2:
            j = rng.randint(0, len(sentences) - 2)
            sentences[j], sentences[j + 1] = sentences[j + 1], sentences[j]
            out = "".join(sentences)

    return out


def load_template(path: Path) -> tuple[list[str], list[str]]:
    """回傳 (authors_pool, contents_pool)。"""
    authors: list[str] = []
    contents: list[str] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            a = (row.get("name") or "").strip()
            c = (row.get("content") or "").strip()
            if a and c:
                authors.append(a)
                contents.append(c)
    if not authors:
        raise ValueError(f"No usable rows in template: {path}")
    return authors, contents


def main() -> int:
    args = parse_args()
    rng = random.Random(args.seed)

    cwd = Path.cwd()
    in_path = Path(args.input)
    if not in_path.is_absolute():
        # 先看 cwd，找不到再 fallback 到 data/ 目錄
        candidate = cwd / in_path
        if candidate.exists():
            in_path = candidate
        else:
            in_path = Path(__file__).parent / in_path.name
    in_path = in_path.resolve()

    out_path = Path(args.output)
    if not out_path.is_absolute():
        out_path = (cwd / out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    authors, contents = load_template(in_path)
    print(f"[generate] template: {in_path} (authors={len(authors)}, contents={len(contents)})")

    start = parse_date(args.from_date)
    end = parse_date(args.to_date)

    n_authors = len(authors)
    n_contents = len(contents)

    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "date", "content"])

        for i in range(args.n):
            a = authors[rng.randrange(n_authors)]
            c = perturb_content(contents[rng.randrange(n_contents)], rng)
            d = random_date(start, end, rng)
            writer.writerow([a, d, c])

            if (i + 1) % 100_000 == 0:
                print(f"  written {i + 1:,} rows")

    print(f"[generate] done: {out_path} ({args.n:,} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
