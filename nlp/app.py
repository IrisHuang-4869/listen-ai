import os
import re
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

# ── 字典法詞表（Lexicon-based fallback） ─────────────────────────────────────

POSITIVE_WORDS = {
    "good",
    "great",
    "excellent",
    "love",
    "awesome",
    "happy",
    "amazing",
    "nice",
    "best",
    "positive",
    "fast",
    "smooth",
    "reliable",
}

POSITIVE_WORDS_ZH_TW = {
    "好",
    "很好",
    "優秀",
    "喜歡",
    "讚",
    "開心",
    "高興",
    "棒",
    "最佳",
    "正面",
    "快速",
    "順暢",
    "可靠",
    "滿意",
    "推薦",
}

NEGATIVE_WORDS = {
    "bad",
    "terrible",
    "awful",
    "hate",
    "worst",
    "slow",
    "bug",
    "bugs",
    "issue",
    "issues",
    "angry",
    "broken",
    "negative",
    "expensive",
}

NEGATIVE_WORDS_ZH_TW = {
    "差",
    "糟糕",
    "很糟",
    "討厭",
    "最差",
    "慢",
    "錯誤",
    "問題",
    "生氣",
    "壞掉",
    "負面",
    "昂貴",
    "失望",
    "卡頓",
}

NEGATION_WORDS = {
    "not",
    "never",
    "no",
    "hardly",
    "不",
    "沒",
    "無",
    "未",
    "別",
    "不是",
}

POSITIVE_WORDS_ALL = POSITIVE_WORDS | POSITIVE_WORDS_ZH_TW
NEGATIVE_WORDS_ALL = NEGATIVE_WORDS | NEGATIVE_WORDS_ZH_TW

CJK_LEXICON_TERMS = sorted(
    POSITIVE_WORDS_ZH_TW | NEGATIVE_WORDS_ZH_TW | {w for w in NEGATION_WORDS if re.search(r"[\u4e00-\u9fff]", w)},
    key=len,
    reverse=True,
)


def _tokenize_cjk_segment(segment: str) -> list[str]:
    tokens: list[str] = []
    idx = 0

    # Use longest-match first so multi-character words (e.g. "不是", "很糟") are preserved.
    while idx < len(segment):
        match = ""
        for term in CJK_LEXICON_TERMS:
            if segment.startswith(term, idx):
                match = term
                break

        if match:
            tokens.append(match)
            idx += len(match)
        else:
            tokens.append(segment[idx])
            idx += 1

    return tokens


def tokenize(text: str) -> list[str]:
    raw_tokens = re.findall(r"[a-zA-Z']+|[\u4e00-\u9fff]+", text.lower())
    tokens: list[str] = []

    for raw in raw_tokens:
        if re.fullmatch(r"[\u4e00-\u9fff]+", raw):
            tokens.extend(_tokenize_cjk_segment(raw))
        else:
            tokens.append(raw)

    return tokens


def classify_text(text: str) -> tuple[str, int]:
    tokens = tokenize(text)
    score = 0
    previous_tokens = ["", ""]

    for token in tokens:
        is_negated = any(prev in NEGATION_WORDS for prev in previous_tokens)

        if token in POSITIVE_WORDS_ALL:
            score += -1 if is_negated else 1
        elif token in NEGATIVE_WORDS_ALL:
            score += 1 if is_negated else -1

        previous_tokens = [previous_tokens[-1], token]

    if score > 0:
        return "positive", score
    if score < 0:
        return "negative", score
    return "neutral", score


# ── TF-IDF 模型（主要方法） ───────────────────────────────────────────────────

_ML_MODEL: dict | None = None  # {"vectorizer", "centroids", "labels"}


def _load_ml_model() -> dict | None:
    """載入 train.py 產生的 TF-IDF + centroid 模型；失敗則回傳 None。"""
    model_path = Path(__file__).parent / "model" / "tfidf_centroid.pkl"
    if not model_path.exists():
        return None
    try:
        import joblib  # type: ignore
        return joblib.load(model_path)
    except Exception as exc:
        print(f"[nlp] 無法載入 TF-IDF 模型：{exc}，改用字典法")
        return None


def classify_text_ml(text: str, model: dict) -> tuple[str, float]:
    """
    純 TF-IDF 分類：計算輸入向量與各類別 centroid 的 cosine similarity，
    取最相似者。回傳 (label, similarity)。
    """
    from sklearn.metrics.pairwise import cosine_similarity  # type: ignore

    vec = model["vectorizer"].transform([text])
    sims = cosine_similarity(vec, model["centroids"])[0]
    best_idx = int(sims.argmax())
    return str(model["labels"][best_idx]), float(sims[best_idx])


# ── FastAPI 應用程式 ───────────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _ML_MODEL
    _ML_MODEL = _load_ml_model()
    if _ML_MODEL is not None:
        print("[nlp] TF-IDF 模型載入成功，使用 TF-IDF 模式")
    else:
        print("[nlp] 未找到 TF-IDF 模型，使用字典法（Lexicon）模式")
    yield


app = FastAPI(title="listen-ai-nlp", lifespan=lifespan)


class SentimentRequest(BaseModel):
    texts: list[str]


class SentimentItem(BaseModel):
    text: str
    label: str
    score: float  # TF-IDF 模式為 cosine similarity（0–1），字典法為符號分數（整數轉 float）


class SentimentResponse(BaseModel):
    sentiment_percentage: dict[str, float]
    classifications: list[SentimentItem]


@app.get("/health")
def health() -> dict[str, str]:
    mode = "tfidf" if _ML_MODEL is not None else "lexicon"
    return {
        "status": "ok",
        "service": "nlp",
        "port": os.getenv("NLP_PORT", "8001"),
        "mode": mode,
    }


@app.post("/sentiment", response_model=SentimentResponse)
def sentiment(req: SentimentRequest) -> SentimentResponse:
    results: list[SentimentItem] = []
    counts = Counter({"positive": 0, "neutral": 0, "negative": 0})

    for text in req.texts:
        if _ML_MODEL is not None:
            label, confidence = classify_text_ml(text, _ML_MODEL)
            score = confidence
        else:
            label, raw_score = classify_text(text)
            score = float(raw_score)

        counts[label] += 1
        results.append(SentimentItem(text=text, label=label, score=score))

    total = max(1, len(req.texts))
    sentiment_percentage = {
        "positive": round((counts["positive"] / total) * 100, 2),
        "neutral": round((counts["neutral"] / total) * 100, 2),
        "negative": round((counts["negative"] / total) * 100, 2),
    }

    return SentimentResponse(
        sentiment_percentage=sentiment_percentage,
        classifications=results,
    )
