"""Load a ~10,000-review product feedback dataset from Hugging Face Hub with sentiment and topic labels."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

TOPIC_RULES: list[tuple[str, tuple[str, ...]]] = [
    (
        "Shipping & Packaging",
        ("ship", "shipping", "deliver", "delivery", "package", "packaging", "box", "arrived", "late", "delay", "carrier", "damaged in"),
    ),
    (
        "Build Quality & Defects",
        ("broken", "break", "broke", "defect", "defective", "cheap", "plastic", "crack", "cracked", "stopped working", "fell apart", "durable", "quality", "flimsy", "malfunction", "leak"),
    ),
    (
        "Sizing, Fit & Compatibility",
        ("size", "fit", "small", "large", "tight", "loose", "compatible", "fitment", "battery", "charge", "charger", "plug", "cable", "setup", "install"),
    ),
    (
        "Customer Support & Refunds",
        ("return", "refund", "warranty", "customer service", "support", "seller", "replace", "replacement", "exchange", "money back", "response"),
    ),
    (
        "Value & Product Experience",
        ("price", "worth", "value", "great", "love", "awesome", "excellent", "recommend", "works", "perfect", "expect", "disappoint"),
    ),
]


@dataclass
class PreparedDataset:
    """Train/test splits of labeled product reviews."""

    train_df: pd.DataFrame
    test_df: pd.DataFrame
    complaint_themes: list[dict]


def assign_weak_topic(text: str) -> str:
    """Assign an interpretable feedback theme via domain keyword cues."""
    low = text.lower()
    best_topic = "Value & Product Experience"
    best_hits = 0
    for topic, keywords in TOPIC_RULES:
        hits = sum(1 for kw in keywords if kw in low)
        if hits > best_hits:
            best_hits = hits
            best_topic = topic
    return best_topic


def discover_complaint_themes(negative_texts: list[str], n_topics: int = 3) -> list[dict]:
    """Use TF-IDF + NMF topic clustering on negative reviews to surface recurring complaint themes."""
    if not negative_texts:
        return []
    vectorizer = TfidfVectorizer(
        max_features=3000,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=3,
    )
    tfidf = vectorizer.fit_transform(negative_texts)
    nmf = NMF(n_components=n_topics, random_state=42, max_iter=300)
    doc_topic = nmf.fit_transform(tfidf)
    feature_names = np.array(vectorizer.get_feature_names_out())

    assigned = doc_topic.argmax(axis=1)
    total_neg = len(negative_texts)
    themes: list[dict] = []
    used_labels: set[str] = set()
    for idx in range(n_topics):
        top_term_idx = nmf.components_[idx].argsort()[-8:][::-1]
        terms = [str(feature_names[i]) for i in top_term_idx]
        count = int((assigned == idx).sum())
        share = round(count / max(total_neg, 1), 4)
        theme_label, recommendation = _interpret_cluster(terms)
        if theme_label in used_labels:
            theme_label = f"{theme_label} ({', '.join(terms[:2])})"
        used_labels.add(theme_label)
        themes.append(
            {
                "cluster_id": idx,
                "theme": theme_label,
                "negative_review_count": count,
                "share_of_negative_reviews": share,
                "top_terms": terms,
                "product_recommendation": recommendation,
            }
        )
    themes.sort(key=lambda t: t["negative_review_count"], reverse=True)
    return themes


def _interpret_cluster(terms: list[str]) -> tuple[str, str]:
    joined = " ".join(terms)
    if any(k in joined for k in ("ship", "box", "arriv", "deliver", "packag", "return", "refund")):
        return (
            "Fulfillment, Packaging & Return Friction",
            "Audit protective packaging standards and streamline automated self-serve return/replacement workflows.",
        )
    if any(k in joined for k in ("broke", "broken", "cheap", "work", "stop", "defect", "plastic", "qualit")):
        return (
            "Early Hardware Defects & Material Durability",
            "Tighten factory QA burn-in checks on high-failure SKUs and replace brittle enclosure components.",
        )
    if any(k in joined for k in ("diaper", "pampers", "baby", "swaddler", "cruiser", "leak", "dry")):
        return (
            "Product Fit, Leakage & Material Performance",
            "Tighten supplier batch QA tolerances, update weight/sizing charts, and flag formula or fit changes on listings.",
        )
    if any(k in joined for k in ("movie", "film", "dvd", "watch", "album", "cd", "soundtrack")):
        return (
            "Media & Entertainment Content Dissatisfaction",
            "Improve content previews, edition/format metadata, and clear genre expectations on catalog pages.",
        )
    if any(k in joined for k in ("book", "read", "author", "story", "novel", "writing")):
        return (
            "Book Pacing, Editing & Content Expectations",
            "Surface sample chapters, binding/print specs, and verified reader summaries prominently prior to checkout.",
        )
    if any(k in joined for k in ("fit", "size", "small", "charg", "batter", "use", "instruct")):
        return (
            "Sizing, Compatibility & Setup Clarity",
            "Add prominent compatibility matrices, visual sizing guides, and quick-start setup cards to product pages.",
        )
    return (
        "Product Expectations & Value Mismatch",
        "Clarify product specifications and real-world photos in listings to align buyer expectations before purchase.",
    )


def build_product_review_dataset(
    total_samples: int = 10000,
    test_ratio: float = 0.2,
    save_dir: Path | None = None,
) -> PreparedDataset:
    """Stream real Amazon English product reviews from Hugging Face and build balanced train/test splits."""
    stream = load_dataset("fancyzhx/amazon_polarity", split="train", streaming=True)
    rows: list[dict] = []
    target_pool = max(total_samples + 4000, 14000)
    for row in stream:
        title = str(row.get("title") or "").strip()
        content = str(row.get("content") or "").strip()
        combined_text = f"{title}. {content}".strip(" .") if title else content
        if len(combined_text) < 25:
            continue
        label = int(row["label"])
        rows.append(
            {
                "text": combined_text,
                "sentiment_label": label,
                "sentiment": "positive" if label == 1 else "negative",
            }
        )
        if len(rows) >= target_pool:
            break

    df = pd.DataFrame(rows)
    half = total_samples // 2
    neg_df = df[df["sentiment_label"] == 0].sample(n=half, random_state=42)
    pos_df = df[df["sentiment_label"] == 1].sample(n=half, random_state=42)
    combined = pd.concat([neg_df, pos_df], ignore_index=True).sample(frac=1.0, random_state=42).reset_index(drop=True)

    # Synthesize realistic timestamps over 12 weeks for trend dashboarding.
    base_dates = pd.date_range("2026-08-01", periods=84, freq="D")
    rng = np.random.default_rng(42)
    combined["review_date"] = pd.Series(rng.choice(base_dates, size=len(combined))).dt.strftime("%Y-%m-%d")
    combined["topic"] = combined["text"].astype(str).map(assign_weak_topic)

    split_idx = int(len(combined) * (1.0 - test_ratio))
    train_df = combined.iloc[:split_idx].reset_index(drop=True)
    test_df = combined.iloc[split_idx:].reset_index(drop=True)

    neg_texts = combined[combined["sentiment_label"] == 0]["text"].astype(str).tolist()
    themes = discover_complaint_themes(neg_texts, n_topics=3)

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        train_df.to_parquet(save_dir / "train.parquet", index=False)
        test_df.to_parquet(save_dir / "test.parquet", index=False)

    return PreparedDataset(train_df=train_df, test_df=test_df, complaint_themes=themes)
