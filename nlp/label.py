"""
label.py – 建立平衡的三分類情感標註資料集。

資料來源策略：
  positive / negative：
    從 HuggingFace `t1annnnn/Chinese_sentimentAnalyze` 取樣。
    該資料集含 148,036 筆簡體中文電商評論與微博文字，
    label=0 → negative，label=1 → positive，類別各約 7.4 萬筆。

  neutral：
    `t1annnnn` 無 neutral 標籤，而 `posts.csv` 幾乎全部為 positive。
    因此採用 **低信心策略**：對 t1annnnn 的 pos/neg 樣本執行 DistilBERT 推論，
    選出 max confidence 最低（兩類差異最小）的樣本作為 neutral 近似，
    再以 posts.csv 推論結果補充。

使用方式：
    python label.py \\
        --csv ../data/posts.csv \\
        --out ../data/labeled_sample.csv \\
        --n-pos 500 --n-neg 500 --n-neu 200 \\
        --seed 42

輸出：
    CSV 欄位：content, label, score, source
    source 欄位：hf_dataset 或 hf_neutral
"""

import argparse
import csv
import random
from collections import Counter

HF_DATASET = "t1annnnn/Chinese_sentimentAnalyze"
LM_MODEL_ID = "lxyuan/distilbert-base-multilingual-cased-sentiments-student"
MAX_TEXT_CHARS = 512
NEUTRAL_POOL_SIZE = 3000  # 從 HF 資料集中掃描多少筆以找 neutral


# ── HuggingFace 取樣（positive / negative） ──────────────────────────────────

def sample_from_hf(n_pos: int, n_neg: int, seed: int) -> list[dict]:
    """從 t1annnnn/Chinese_sentimentAnalyze 取樣 positive 與 negative。"""
    from datasets import load_dataset  # type: ignore

    print(f"[label.py] 載入 HuggingFace 資料集：{HF_DATASET} …")
    ds = load_dataset(HF_DATASET, split="train")
    print(f"[label.py] 資料集共 {len(ds)} 筆")

    rng = random.Random(seed)

    positives = [r for r in ds if r["label"] == 1]
    negatives = [r for r in ds if r["label"] == 0]
    print(f"  positive 可用：{len(positives)}，negative 可用：{len(negatives)}")

    sampled_pos = rng.sample(positives, min(n_pos, len(positives)))
    sampled_neg = rng.sample(negatives, min(n_neg, len(negatives)))

    rows = []
    for r in sampled_pos:
        rows.append({
            "content": r["text"][:MAX_TEXT_CHARS],
            "label": "positive",
            "score": 1.0,
            "source": "hf_dataset",
        })
    for r in sampled_neg:
        rows.append({
            "content": r["text"][:MAX_TEXT_CHARS],
            "label": "negative",
            "score": 1.0,
            "source": "hf_dataset",
        })

    print(f"[label.py] HF 取樣完成：positive={len(sampled_pos)}, negative={len(sampled_neg)}")
    return rows, ds  # 同時回傳 ds 供後續 neutral 使用


# ── neutral 取樣（低信心策略） ────────────────────────────────────────────────

def sample_neutrals_low_confidence(
    ds, n_neu: int, seed: int, exclude_indices: set
) -> list[dict]:
    """
    對 HF 資料集的候選樣本執行 DistilBERT 推論，
    選出 max_confidence 最低（語義最模糊）的樣本，標記為 neutral。

    低信心 ≈ 模型對正負感均不確定 ≈ 中性語義。
    """
    from transformers import pipeline  # type: ignore
    import numpy as np  # type: ignore

    rng = random.Random(seed + 99)

    # 從尚未使用的資料中隨機取候選池
    all_indices = [i for i in range(len(ds)) if i not in exclude_indices]
    pool_indices = rng.sample(all_indices, min(NEUTRAL_POOL_SIZE, len(all_indices)))
    pool_texts = [ds[i]["text"][:MAX_TEXT_CHARS] for i in pool_indices]

    print(f"[label.py] 載入模型推論 neutral 候選（{len(pool_texts)} 筆）…")
    classifier = pipeline(
        "text-classification",
        model=LM_MODEL_ID,
        top_k=None,
        device=-1,
        truncation=True,
        max_length=128,
    )

    scored: list[tuple[float, str]] = []  # (max_confidence, text)
    batch_size = 32
    for i in range(0, len(pool_texts), batch_size):
        batch = pool_texts[i : i + batch_size]
        preds = classifier(batch)
        for text, pred_list in zip(batch, preds):
            max_conf = max(p["score"] for p in pred_list)
            scored.append((max_conf, text))
        print(f"  {min(i + batch_size, len(pool_texts))}/{len(pool_texts)}", end="\r", flush=True)
    print()

    # 按信心從低到高排序，取前 n_neu 筆（最模糊 = 最接近中立）
    scored.sort(key=lambda x: x[0])
    neutrals = []
    for conf, text in scored[:n_neu]:
        neutrals.append({
            "content": text,
            "label": "neutral",
            "score": round(conf, 4),
            "source": "hf_neutral",
        })

    print(f"[label.py] neutral 取樣完成：{len(neutrals)} 筆（平均信心：{np.mean([r['score'] for r in neutrals]):.3f}）")
    return neutrals


# ── 主程式 ────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="建立平衡三分類情感標註資料集")
    parser.add_argument("--csv", default="../data/posts.csv", help="posts.csv 路徑（保留供參考）")
    parser.add_argument("--out", default="../data/labeled_sample.csv", help="輸出 CSV 路徑")
    parser.add_argument("--n-pos", type=int, default=500, help="positive 取樣數")
    parser.add_argument("--n-neg", type=int, default=500, help="negative 取樣數")
    parser.add_argument("--n-neu", type=int, default=200, help="neutral 取樣數")
    parser.add_argument("--seed", type=int, default=42, help="隨機種子")
    args = parser.parse_args()

    # 步驟 1：從 HuggingFace 取 positive / negative
    hf_rows, ds = sample_from_hf(args.n_pos, args.n_neg, args.seed)

    # 記錄已使用的索引（避免 neutral 候選池重複）
    used_texts = {r["content"] for r in hf_rows}
    used_indices: set[int] = set()
    for i in range(len(ds)):
        if ds[i]["text"][:MAX_TEXT_CHARS] in used_texts:
            used_indices.add(i)

    # 步驟 2：以低信心策略從 HF 資料集取 neutral
    neu_rows = sample_neutrals_low_confidence(ds, args.n_neu, args.seed, used_indices)

    all_rows = hf_rows + neu_rows
    random.seed(args.seed)
    random.shuffle(all_rows)

    dist = Counter(r["label"] for r in all_rows)
    print(f"\n[label.py] 最終分布：{dict(dist)}（共 {len(all_rows)} 筆）")

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["content", "label", "score", "source"])
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"[label.py] 已寫入 {args.out}")


if __name__ == "__main__":
    main()
