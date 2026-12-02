"""Run the original recipe where OS shared-memory workers are unavailable.

The streaming loader only iterates reviews in one process. Temporarily disable
its optional Torch worker integration, then restore it before Trainer runs.
The dataset selection, preprocessing, model, epochs and evaluation are unchanged.
"""
import datasets.config
import feedback_engine.train as training

original_prepare = training.build_product_review_dataset


def prepare_single_process(*args, **kwargs):
    torch_integration = datasets.config.TORCH_AVAILABLE
    datasets.config.TORCH_AVAILABLE = False
    try:
        return original_prepare(*args, **kwargs)
    finally:
        datasets.config.TORCH_AVAILABLE = torch_integration


if __name__ == "__main__":
    training.build_product_review_dataset = prepare_single_process
    training.main()
