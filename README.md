# Customer Feedback Sentiment & NLP Analytics Engine

An end-to-end NLP analytics and inference service that fine-tunes a Hugging Face Transformer (`distilbert-base-uncased`) on **10,000 real product reviews** (`fancyzhx/amazon_polarity`), benchmarks a **spaCy + NLTK** preprocessing pipeline, surfaces recurring complaint themes via **TF-IDF + NMF topic clustering**, builds **Matplotlib & Plotly dashboards**, and serves real-time predictions via a **FastAPI** REST API.

## Architecture

```mermaid
flowchart LR
    A["10,000 Product Reviews (Hugging Face)"] --> B["spaCy + NLTK Preprocessing (Negation-Aware Lemmatization & Cleaning)"]
    B --> C["Fine-Tuned DistilBERT Sentiment Classifier (PyTorch MPS)"]
    B --> D["TF-IDF + Logistic Regression Topic Classifier"]
    A --> E["NMF Topic Clustering on Negative Reviews (Top 3 Complaint Themes)"]
    C & D & E --> F["Matplotlib PNG & Plotly Interactive HTML Dashboards"]
    C & D --> G["FastAPI REST Service (/predict, /predict/batch, /insights)"]
```

## Model & Preprocessing Evaluation

Trained and evaluated on `fancyzhx/amazon_polarity` (`8,000` training / `2,000` held-out test reviews) on Apple Silicon (`mps`) — full details in [eval/results.md](eval/results.md):

| Metric | Measured Result |
| :--- | :---: |
| **Held-Out Sentiment Accuracy (`distilbert-base-uncased`, 2 epochs)** | **91.75%** |
| **Held-Out Sentiment Macro F1** | **91.75%** |
| **Held-Out Topic Classification Accuracy** | **77.45%** |
| **Confusion Matrix (`[[TN, FP], [FN, TP]]`)** | `[[896, 84], [81, 939]]` |
| **Preprocessing Word Reduction (`spaCy` + `NLTK`)** | `79.1 -> 43.1` avg words (**-45.5%**) |
| **1-Epoch Training Time Reduction (`n=2000`, `max_len=128` dynamic vs `256` padded)** | `346.58s -> 89.78s` (**-74.1%**) |

## Dashboards & Surfaced Complaint Themes

![Weekly Sentiment Trend](artifacts/dashboards/sentiment_trends.png)

![Sentiment & Top 3 Complaint Themes](artifacts/dashboards/complaint_themes.png)

*(Interactive Plotly dashboard also generated at [artifacts/dashboards/interactive_dashboard.html](artifacts/dashboards/interactive_dashboard.html).)*

### Top 3 Recurring Complaint Themes (TF-IDF + NMF)

1. **Media & Entertainment Content Dissatisfaction** (**59.6%** of negative reviews; top terms: `movie, just, like, bad, don`)
   * *Product Recommendation:* Improve content previews, edition/format metadata, and clear genre expectations on catalog pages.
2. **Book Pacing, Editing & Content Expectations** (**29.3%** of negative reviews; top terms: `book, read, books, reading, author`)
   * *Product Recommendation:* Surface sample chapters, binding/print specs, and verified reader summaries prominently prior to checkout.
3. **Product Fit, Leakage & Material Performance** (**11.1%** of negative reviews; top terms: `diapers, baby, pampers, dry, baby dry`)
   * *Product Recommendation:* Tighten supplier batch QA tolerances, update weight/sizing charts, and flag formula or fit changes on listings.

## Quickstart & REST API

```bash
# 1. Install dependencies (Python 3.12 via uv)
uv sync --all-groups

# 2. Run unit & FastAPI integration tests
uv run pytest -v

# 3. Train fine-tuned Transformer, topic classifier, and regenerate dashboards
#    (Model weights are gitignored due to GitHub's 100 MB file limit; run this to build artifacts/model/)
uv run python -m feedback_engine.train

# 4. Launch the FastAPI REST server
uv run uvicorn feedback_engine.api:app --reload
```

### Example API Calls

```bash
curl -s http://127.0.0.1:8000/health

curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Arrived late and the plastic hinge cracked on day one."}'

curl -s http://127.0.0.1:8000/insights
```

## Project Structure

```text
feedback-nlp-engine/
├── artifacts/
│   ├── dashboards/
│   │   ├── complaint_themes.png
│   │   ├── dashboard_summary.json
│   │   ├── interactive_dashboard.html
│   │   └── sentiment_trends.png
│   ├── metrics.json
│   └── topic_classifier.joblib
├── eval/
│   └── results.md
├── src/feedback_engine/
│   ├── api.py             # FastAPI REST endpoints (/health, /predict, /predict/batch, /insights)
│   ├── dashboard.py       # Matplotlib PNG & Plotly HTML dashboards
│   ├── dataset.py         # HF streaming loader + weak topic rules + NMF complaint clustering
│   ├── preprocess.py      # Negation-preserving spaCy + NLTK preprocessing pipeline
│   └── train.py           # Fine-tuning, speedup benchmark & evaluation script
└── tests/
    └── test_engine.py
```
