"""Артефакт: нативный LightGBM, медианы обучения, схема признаков и контрольная сумма."""

import gzip
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

from acoustik_emotion.features import FEATURE_VERSION


def save_artifact(model, columns, medians, out_dir, data_sha256):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    content = gzip.compress(model.booster_.model_to_string().encode(), mtime=0)
    metadata = {
        "schema_version": 1,
        "feature_version": FEATURE_VERSION,
        "feature_names": list(columns),
        "medians": {c: float(medians[c]) for c in columns},
        "classes": model.classes_.tolist(),
        "model_sha256": hashlib.sha256(content).hexdigest(),
        "training_data_sha256": data_sha256,
        "lightgbm_version": version("lightgbm"),
        "librosa_version": version("librosa"),
    }
    metadata["model_version"] = hashlib.sha256(
        json.dumps(metadata, sort_keys=True).encode()
    ).hexdigest()[:16]
    (out_dir / "model.txt.gz").write_bytes(content)
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata
