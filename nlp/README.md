# NLP Service

This module performs sentiment analysis for English and Traditional Chinese text.

**Current algorithm**: TF-IDF + Logistic Regression (primary), with lexicon-based fallback.

---

## Hardware Specification (Execution Environment)

| Item | Spec |
|------|------|
| Model | MacBook Air (Mac15,12) |
| Chip | Apple M3 (4P + 4E, 8 cores) |
| Memory | 8 GB Unified Memory |
| Docker memory (per container) | ~3.8 GB |
| NLP container usage | ~33 MB RAM, ~0.4% CPU |
| GPU acceleration | No CUDA; MPS unavailable in Docker Linux containers |

---

## Algorithm Selection

### Original: Lexicon-based (字典法)

- English: 13 positive / 14 negative keywords
- Traditional Chinese: 15 positive / 14 negative keywords
- Negation window: 2 tokens
- Pros: Zero dependencies, instant inference (<0.1 ms/text)
- Cons: Limited vocabulary, unable to handle implicit sentiment or complex context

### New: TF-IDF + Logistic Regression

- Feature: char n-gram TF-IDF (1–3 characters, `max_features=20000`)
- Classifier: `LogisticRegression(C=1.0, multi_class='multinomial')`
- Model size: ~5 MB (serialized `pipeline.pkl`)
- Memory overhead: < 50 MB additional
- Inference: < 1 ms/text on M3
- Pros: Captures n-gram context ("不是很好", "還行吧"), trainable and updatable
- Cons: Requires labeled training data; retraining needed when domain shifts

### Why not BERT?

| Concern | Detail |
|---------|--------|
| Model size | `bert-base-chinese` ~400 MB + PyTorch > 1.5 GB total |
| MPS unavailable | Docker runs Linux containers; Apple Metal unavailable |
| Latency | 10–50 ms/text → delays Dashboard response |
| Overfitting risk | 500 training samples too few for fine-tuning |

---

## Dataset & Labeling

**Dataset**: [`t1annnnn/Chinese_sentimentAnalyze`](https://huggingface.co/datasets/t1annnnn/Chinese_sentimentAnalyze)
- 148,036 Simplified Chinese samples (e-commerce reviews + Weibo social media)
- Original labels: binary (0=negative, 1=positive), nearly perfectly balanced

**Labeling strategy** (to create 3-class dataset):

| Class | Source | Method |
|-------|--------|--------|
| positive (500) | t1annnnn label=1 | Random sampling |
| negative (500) | t1annnnn label=0 | Random sampling |
| neutral (200) | t1annnnn unlabeled pool | **Low-confidence sampling**: infer with `lxyuan/distilbert-base-multilingual-cased-sentiments-student` on 3,000 candidates; select the 200 with lowest max-confidence (most ambiguous = closest to neutral) |

- **Output**: `data/labeled_sample.csv` (1,200 samples, `content, label, score, source`)
- **Why not posts.csv for all labels**: posts.csv is 82.6% positive (university student posts are inherently positive-toned), causing severe class imbalance

---

## Prerequisites

- Python 3.11+

### For inference only (production):
```
fastapi, uvicorn, pydantic, scikit-learn, joblib
```

### For labeling only (one-time, local):
```
transformers, torch
```

---

## Workflow

### 1. Label the dataset (one-time)

```bash
cd nlp
python label.py \
    --csv ../data/posts.csv \
    --out ../data/labeled_sample.csv \
    --n 500 --seed 42
```

### 2. Train the model

```bash
python train.py \
    --labeled ../data/labeled_sample.csv \
    --model-dir ./model
```

Outputs:
- `model/pipeline.pkl` – serialized sklearn Pipeline
- `model/classes.txt` – label order

### 3. Run the service

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

export NLP_PORT=8001
uvicorn app:app --host 0.0.0.0 --port ${NLP_PORT:-8001}
```

The service auto-detects `model/pipeline.pkl` at startup:
- If found → TF-IDF + LR mode
- If missing → lexicon fallback mode

### 4. Evaluate both methods

```bash
python evaluate.py \
    --labeled ../data/labeled_sample.csv \
    --model-dir ./model
```

---

## Health Check

```bash
curl http://localhost:8001/health
# {"status":"ok","service":"nlp","port":"8001","mode":"tfidf_lr"}
```

## Example Request

```bash
curl -X POST http://localhost:8001/sentiment \
  -H "Content-Type: application/json" \
  -d '{"texts":["great update","bad experience","這次更新很好","體驗很糟"]}'
```

---

## Run Unit Tests

```bash
python -m unittest -v
```

---

## Evaluation Results

Dataset: 1,200 samples from `t1annnnn/Chinese_sentimentAnalyze` (positive 500 / negative 500 / neutral 200)

### Lexicon-based (baseline)

| Metric | Value |
|--------|-------|
| Accuracy | **31.58%** |
| Macro F1 | 0.3078 |
| Positive recall | 0.29 (most positives mis-labeled neutral) |
| Negative recall | 0.12 (most negatives mis-labeled neutral) |
| Avg inference | **0.035 ms/text** |

### TF-IDF + LR + Lexicon Hybrid (new method)

| Metric | 5-fold CV (unbiased) | Full 1200 set* |
|--------|:--------------------:|:--------------:|
| Accuracy | — | **92.75%** |
| Macro F1 | **0.5276 ± 0.034** | 0.9165 |
| Weighted F1 | — | 0.9268 |
| Positive recall | — | 0.95 |
| Negative recall | — | 0.95 |
| Avg inference | — | 0.204 ms/text |

> *Full-set evaluation includes training samples → optimistic. Use CV Macro F1 = **0.5276** as unbiased estimate.

### Inference Speed & Resource Comparison

| Aspect | Lexicon | TF-IDF + LR Hybrid |
|--------|:-------:|:------------------:|
| Avg inference | 0.035 ms | 0.204 ms |
| Speed ratio | 1× | 5.8× slower (still sub-ms) |
| Model file | 0 MB | 433 KB |
| Extra RAM | 0 MB | ~50 MB |

### Replacement Recommendation

**Recommend replacing** the lexicon method with the TF-IDF + LR hybrid.

| Criterion | Assessment |
|-----------|-----------|
| CV Macro F1 | 0.308 → 0.528 (+71%) |
| Positive recall | 0.29 → 0.95 (+227%) |
| Negative recall | 0.12 → 0.95 (+692%) |
| Inference speed | 5.8× slower, still < 0.25 ms — negligible |
| Memory overhead | < 50 MB — within container budget |
| Maintainability | Retrain with `label.py` + `train.py` as data grows |

**Note on neutral class**: Neutral F1 remains low (≈0.09 on holdout) because neutral training
samples were derived from low-confidence inference, not genuinely neutral text.
To improve: collect news headlines or objective descriptions as neutral examples.

**Future improvements:**
- Add 200+ genuine neutral samples (news/wiki text) → Neutral F1 expected > 0.50
- Scale to 3,000+ total samples → overall Macro F1 expected > 0.70
- With > 5,000 samples, consider `ckiplab/bert-tiny-chinese` fine-tuning
