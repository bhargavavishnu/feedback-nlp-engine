# Feedback Engine Training & Evaluation Report

- **Dataset:** `fancyzhx/amazon_polarity (10,000 balanced product reviews)` (10,000 reviews: 8,000 train / 2,000 held-out test)
- **Device & Base Transformer:** `cpu` | `distilbert-base-uncased` (2 epochs, `lr=3e-5`)
- **Held-Out Sentiment Accuracy:** **91.70%** (Macro F1: **91.70%**)
- **Held-Out Topic Classification Accuracy:** **77.45%**
- **Full Training Wall Time:** 1033.43 s

## NLP Preprocessing Benchmark (`spaCy` + `NLTK`)

- **Average Word Count:** 79.1 words (raw) -> 43.1 words (preprocessed, `+45.5%`)
- **1-Epoch Timing Benchmark (`n=2000`):** 360.25s (raw) vs **101.79s** (preprocessed) -> **+71.7% training time reduction**

## Top 3 Recurring Complaint Themes (NMF Topic Clustering)

- **Media & Entertainment Content Dissatisfaction** (59.6% of negative reviews, top terms: `movie, just, like, bad, don`)
  - *Recommendation:* Improve content previews, edition/format metadata, and clear genre expectations on catalog pages.
- **Book Pacing, Editing & Content Expectations** (29.3% of negative reviews, top terms: `book, read, books, reading, author`)
  - *Recommendation:* Surface sample chapters, binding/print specs, and verified reader summaries prominently prior to checkout.
- **Product Fit, Leakage & Material Performance** (11.1% of negative reviews, top terms: `diapers, baby, pampers, dry, baby dry`)
  - *Recommendation:* Tighten supplier batch QA tolerances, update weight/sizing charts, and flag formula or fit changes on listings.
