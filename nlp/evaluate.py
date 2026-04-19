"""
evaluate.py – 比較字典法與 TF-IDF 兩種情感分析方法。

使用方式（需先執行 label.py 與 train.py）：
    python evaluate.py \
        --labeled ../data/labeled_sample.csv \
        --model-dir ./model

輸出：
  - Accuracy、Macro F1、Weighted F1
  - 完整 classification_report（precision / recall / f1 per class）
  - 混淆矩陣
  - 推理時間比較
"""

import argparse
import csv
import sys
import time
from pathlib import Path


# ── 字典法（直接從 app.py 匯入核心函式）───────────────────────────────────────

def _load_lexicon_classifier():
    """動態載入 app.py 中的 classify_text，避免啟動 FastAPI。"""
    import importlib.util, os

    spec = importlib.util.spec_from_file_location(
        "app_module", Path(__file__).parent / "app.py"
    )
    mod = importlib.util.module_from_spec(spec)  # type: ignore
    spec.loader.exec_module(mod)  # type: ignore
    return mod.classify_text


# ── 工具函式 ──────────────────────────────────────────────────────────────────

def load_labeled(path: str) -> tuple[list[str], list[str]]:
    texts, labels = [], []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            texts.append(row["content"])
            labels.append(row["label"])
    return texts, labels


def print_separator(title: str = "") -> None:
    line = "─" * 60
    if title:
        print(f"\n{line}")
        print(f"  {title}")
        print(line)
    else:
        print(line)


def evaluate_method(
    name: str,
    texts: list[str],
    true_labels: list[str],
    predict_fn,
) -> dict:
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
    )

    print_separator(f"評估：{name}")

    t0 = time.perf_counter()
    pred_labels = [predict_fn(t) for t in texts]
    elapsed = time.perf_counter() - t0

    acc = accuracy_score(true_labels, pred_labels)
    macro_f1 = f1_score(true_labels, pred_labels, average="macro", zero_division=0)
    weighted_f1 = f1_score(
        true_labels, pred_labels, average="weighted", zero_division=0
    )

    print(f"  樣本數       : {len(texts)}")
    print(f"  Accuracy     : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"  Macro F1     : {macro_f1:.4f}")
    print(f"  Weighted F1  : {weighted_f1:.4f}")
    print(f"  總推理時間   : {elapsed*1000:.1f} ms")
    print(f"  平均每筆     : {elapsed/len(texts)*1000:.3f} ms")

    print("\n  Classification Report:")
    report = classification_report(
        true_labels,
        pred_labels,
        labels=["positive", "neutral", "negative"],
        zero_division=0,
    )
    for line in report.splitlines():
        print(f"    {line}")

    print("\n  混淆矩陣（列=真實, 欄=預測）：")
    cm = confusion_matrix(
        true_labels, pred_labels, labels=["positive", "neutral", "negative"]
    )
    headers = ["pos", "neu", "neg"]
    print(f"    {'':10}" + "".join(f"{h:>8}" for h in headers))
    for row_label, row in zip(["pos(真)", "neu(真)", "neg(真)"], cm):
        print(f"    {row_label:10}" + "".join(f"{v:>8}" for v in row))

    return {
        "name": name,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "elapsed_ms": elapsed * 1000,
        "per_item_ms": elapsed / len(texts) * 1000,
    }


# ── 主程式 ────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="評估並比較字典法與 TF-IDF")
    parser.add_argument(
        "--labeled",
        default="../data/labeled_sample.csv",
        help="標註資料集路徑",
    )
    parser.add_argument(
        "--model-dir",
        default="./model",
        help="TF-IDF 模型目錄（含 tfidf_centroid.pkl）",
    )
    args = parser.parse_args()

    texts, true_labels = load_labeled(args.labeled)
    print(f"[evaluate.py] 載入 {len(texts)} 筆標註資料")
    from collections import Counter
    dist = Counter(true_labels)
    print(f"  分布：positive={dist['positive']}, neutral={dist['neutral']}, negative={dist['negative']}")

    results = []

    # ── 方法一：字典法 ──────────────────────────────────────────────────────────
    classify_text = _load_lexicon_classifier()

    def lexicon_predict(text: str) -> str:
        label, _ = classify_text(text)
        return label

    results.append(
        evaluate_method("字典法（Lexicon-based）", texts, true_labels, lexicon_predict)
    )

    # ── 方法二：TF-IDF（nearest centroid） ──────────────────────────────────────
    # 注意：評估集包含訓練樣本，結果會較保留測試集偏高。
    # 請參考 train.py 的 5-fold CV 結果以獲取無偏估計。
    model_path = Path(args.model_dir) / "tfidf_centroid.pkl"
    if model_path.exists():
        import joblib
        from sklearn.metrics.pairwise import cosine_similarity

        model = joblib.load(model_path)
        vectorizer = model["vectorizer"]
        centroids = model["centroids"]
        labels_order = model["labels"]

        def ml_predict(text: str) -> str:
            vec = vectorizer.transform([text])
            sims = cosine_similarity(vec, centroids)[0]
            return str(labels_order[int(sims.argmax())])

        results.append(
            evaluate_method("TF-IDF (Nearest Centroid)", texts, true_labels, ml_predict)
        )
    else:
        print(f"\n[evaluate.py] 找不到模型檔 {model_path}，請先執行 train.py")
        print("  僅輸出字典法結果。")

    # ── 綜合對比 ───────────────────────────────────────────────────────────────
    if len(results) >= 2:
        print_separator("綜合對比")
        fmt = f"  {'方法':<30} {'Accuracy':>10} {'Macro F1':>10} {'Weighted F1':>12} {'平均ms/筆':>12}"
        print(fmt)
        print("  " + "─" * 78)
        for r in results:
            print(
                f"  {r['name']:<30} {r['accuracy']:>10.4f} {r['macro_f1']:>10.4f}"
                f" {r['weighted_f1']:>12.4f} {r['per_item_ms']:>12.3f}"
            )

        baseline, new_model = results[0], results[1]
        f1_gain = new_model["macro_f1"] - baseline["macro_f1"]
        speed_ratio = new_model["per_item_ms"] / max(baseline["per_item_ms"], 0.001)
        print(f"\n  Macro F1 提升：{f1_gain:+.4f}")
        print(f"  推理速度比（新/舊）：{speed_ratio:.1f}x")

        print_separator("取代建議")
        if new_model["macro_f1"] > 0.70 and f1_gain > 0.05:
            print("  ✔ 建議以 TF-IDF 取代字典法")
            print(f"    Macro F1 {baseline['macro_f1']:.4f} → {new_model['macro_f1']:.4f}（提升 {f1_gain:+.4f}）")
        elif f1_gain > 0:
            print("  △ TF-IDF 略優於字典法，但 Macro F1 未達 0.70")
            print("    建議擴充標註資料集或調整特徵工程設定後再評估。")
        else:
            print("  ✘ TF-IDF 未明顯優於字典法，請檢查標註品質或特徵設定。")


if __name__ == "__main__":
    main()
