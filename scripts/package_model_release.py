"""Package genuine completed training artifacts with reproducible provenance."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metrics = json.loads((ROOT / "artifacts/metrics.json").read_text())
    config = ROOT / "artifacts/model/config.json"
    if not config.is_file() or not list((ROOT / "artifacts/model").glob("*.safetensors")):
        raise RuntimeError("Completed trained weights are required")
    if metrics["train_reviews"] != 8000 or metrics["test_reviews"] != 2000:
        raise RuntimeError("Expected the original full training and evaluation split")
    provenance = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "training_source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "recipe": "Original DistilBERT training recipe: 8,000 training reviews, 2 epochs, 2,000 held-out tests; original preprocessing benchmarks and topic classifier.",
        "execution": "Single-process CPU loader; original model and training algorithms unchanged.",
        "dataset": metrics["dataset"],
        "recipe_sha256": {
            name: sha256(ROOT / name)
            for name in [
                "src/feedback_engine/train.py", "src/feedback_engine/dataset.py",
                "src/feedback_engine/preprocess.py", "src/feedback_engine/api.py",
                "scripts/train_single_process.py",
            ]
        },
        "dataset_sha256": {name: sha256(ROOT / "data" / name) for name in ["train.parquet", "test.parquet"]},
        "held_out_sentiment_accuracy": metrics["held_out_sentiment_accuracy"],
        "held_out_topic_accuracy": metrics["held_out_topic_accuracy"],
    }
    (ROOT / "artifacts/model-provenance.json").write_text(json.dumps(provenance, indent=2))
    included = [p for p in (ROOT / "artifacts/model").rglob("*") if p.is_file()]
    included += [ROOT / "artifacts" / name for name in ["topic_classifier.joblib", "metrics.json", "model-provenance.json"]]
    included += [p for p in (ROOT / "artifacts/dashboards").rglob("*") if p.is_file()]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(included):
            archive.write(path, path.relative_to(ROOT))
    release = {
        "tag": args.tag,
        "url": f"https://github.com/bhargavavishnu/feedback-nlp-engine/releases/download/{args.tag}/{args.output.name}",
        "sha256": sha256(args.output),
    }
    (ROOT / "deploy/model-release.json").write_text(json.dumps(release, indent=2))
    print(json.dumps({"files": len(included), "bytes": args.output.stat().st_size, "sha256": release["sha256"]}))


if __name__ == "__main__":
    main()
