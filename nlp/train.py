"""
train.py – 純 TF-IDF + Nearest Centroid 分類器訓練。

方法：
  1. 對訓練集建立 char n-gram TF-IDF vectorizer
  2. 對每個類別計算 TF-IDF 向量平均（centroid）
  3. 預測時計算輸入向量與各 centroid 的 cosine similarity，取最相似類別

使用方式：
    python train.py --labeled ../data/labeled_sample.csv --model-dir ./model
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

LABEL_ORDER = ["positive", "neutral", "negative"]


def load_labeled(path: str) -> tuple[list[str], list[str]]:
    texts, labels = [], []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            t = row.get("content", "").strip()
            l = row.get("label", "").strip().lower()
            if t and l in LABEL_ORDER:
                texts.append(t)
                labels.append(l)
    return texts, labels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labeled", default="../data/labeled_sample.csv")
    parser.add_argument("--model-dir", default="./model")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import joblib
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics import classification_report, f1_score
    from sklearn.metrics.pairwise import cosine_similarity
    from sklearn.model_selection import train_test_split

    print(f"[train.py] 載入 {args.labeled}")
    texts, labels = load_labeled(args.labeled)
    print(f"[train.py] 共 {len(texts)} 筆，分布：{dict(Counter(labels))}")

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=args.seed, stratify=labels
    )

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(1, 3),
        max_features=20000,
        sublinear_tf=True,
    )
    X_train_vec = vectorizer.fit_transform(X_train)

    centroids = {}
    for label in LABEL_ORDER:
        mask = np.array([y == label for y in y_train])
        if mask.any():
            centroids[label] = np.asarray(X_train_vec[mask].mean(axis=0)).ravel()

    centroid_matrix = np.vstack([centroids[l] for l in LABEL_ORDER])

    # 測試集評估
    X_test_vec = vectorizer.transform(X_test)
    sims = cosine_similarity(X_test_vec, centroid_matrix)
    y_pred = [LABEL_ORDER[i] for i in sims.argmax(axis=1)]

    macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
    print(f"\n[train.py] 保留測試集（{len(X_test)} 筆）Macro F1 = {macro_f1:.4f}")
    for line in classification_report(y_test, y_pred, labels=LABEL_ORDER, zero_division=0).splitlines():
        print(f"  {line}")

    # 5-fold CV
    from sklearn.model_selection import StratifiedKFold
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    cv_scores = []
    for fold_train, fold_test in cv.split(texts, labels):
        v = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), max_features=20000, sublinear_tf=True)
        Xt = v.fit_transform([texts[i] for i in fold_train])
        yt = [labels[i] for i in fold_train]
        cents = np.vstack([
            np.asarray(Xt[np.array([y == l for y in yt])].mean(axis=0)).ravel()
            for l in LABEL_ORDER
        ])
        Xv = v.transform([texts[i] for i in fold_test])
        yv = [labels[i] for i in fold_test]
        yp = [LABEL_ORDER[i] for i in cosine_similarity(Xv, cents).argmax(axis=1)]
        cv_scores.append(f1_score(yv, yp, average="macro", zero_division=0))
    print(f"\n[train.py] 5-fold CV Macro F1：{np.mean(cv_scores):.4f} ± {np.std(cv_scores):.4f}")
    print(f"  各折：{[f'{s:.4f}' for s in cv_scores]}")

    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "tfidf_centroid.pkl"
    joblib.dump(
        {"vectorizer": vectorizer, "centroids": centroid_matrix, "labels": LABEL_ORDER},
        model_path,
        compress=3,
    )
    import os
    print(f"\n[train.py] 模型已儲存：{model_path}（{os.path.getsize(model_path)/1024:.1f} KB）")


if __name__ == "__main__":
    main()
