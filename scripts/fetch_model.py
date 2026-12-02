"""Install the checksum-pinned trained release without committing large weights."""
from pathlib import Path, PurePosixPath
import hashlib
import json
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def install_archive(archive: Path, target: Path) -> None:
    with zipfile.ZipFile(archive) as bundle:
        for item in bundle.infolist():
            name = item.filename
            allowed = name.startswith("artifacts/model/") or name in {
                "artifacts/topic_classifier.joblib", "artifacts/metrics.json",
                "artifacts/model-provenance.json",
            } or name.startswith("artifacts/dashboards/")
            resolved = (target / name).resolve()
            if not allowed or ".." in PurePosixPath(name).parts or not resolved.is_relative_to(target.resolve()):
                raise ValueError(f"Unexpected model archive path: {name}")
        bundle.extractall(target)


def main() -> None:
    release = json.loads((ROOT / "deploy/model-release.json").read_text())
    if release.get("status") == "training":
        print("Training is in progress; original prediction endpoints will return 503 until weights are installed.")
        return
    if not release["url"].startswith(
        "https://github.com/bhargavavishnu/feedback-nlp-engine/releases/download/"
    ):
        raise ValueError("Expected this project's public model release")
    with tempfile.TemporaryDirectory() as temporary:
        archive = Path(temporary) / "model.zip"
        digest = hashlib.sha256()
        with urllib.request.urlopen(release["url"], timeout=180) as response, archive.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                digest.update(chunk)
                output.write(chunk)
        if digest.hexdigest() != release["sha256"]:
            raise ValueError("Model archive checksum mismatch")
        install_archive(archive, ROOT)
    if not (ROOT / "artifacts/model/config.json").is_file():
        raise ValueError("Trained model config missing")
    print("Verified and installed trained model release", release["tag"])


if __name__ == "__main__":
    main()
