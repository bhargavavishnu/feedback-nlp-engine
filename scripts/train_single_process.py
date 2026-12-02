"""Run the original recipe where OS shared-memory workers are unavailable.

The streaming loader only iterates reviews in one process. Temporarily disable
its optional Torch worker integration, then restore it before Trainer runs.
The dataset selection, preprocessing, model, epochs and evaluation are unchanged.
"""
import datasets.config
import feedback_engine.train as training
import os
import pandas as pd
from feedback_engine.dataset import PreparedDataset, discover_complaint_themes

original_prepare = training.build_product_review_dataset


def prepare_single_process(*args, **kwargs):
    data_dir = kwargs.get("save_dir")
    if os.getenv("FEEDBACK_REUSE_PREPARED_DATA") == "1" and data_dir is not None:
        train_path, test_path = data_dir / "train.parquet", data_dir / "test.parquet"
        if train_path.is_file() and test_path.is_file():
            train, test = pd.read_parquet(train_path), pd.read_parquet(test_path)
            if len(train) != 8000 or len(test) != 2000:
                raise ValueError("Prepared split differs from the full original recipe")
            combined = pd.concat([train, test], ignore_index=True)
            themes = discover_complaint_themes(combined[combined.sentiment_label == 0].text.tolist())
            print("Reusing the verified 8,000/2,000 prepared review split", flush=True)
            return PreparedDataset(train, test, themes)
    print("Preparing the original balanced 10,000-review dataset", flush=True)
    torch_integration = datasets.config.TORCH_AVAILABLE
    datasets.config.TORCH_AVAILABLE = False
    try:
        return original_prepare(*args, **kwargs)
    finally:
        datasets.config.TORCH_AVAILABLE = torch_integration


if __name__ == "__main__":
    training.build_product_review_dataset = prepare_single_process
    training.main()
