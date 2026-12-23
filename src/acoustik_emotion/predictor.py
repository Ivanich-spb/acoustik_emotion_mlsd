"""Загрузка модели и инференс без дообучения на запросе."""

import gzip
import hashlib
import json
from importlib.metadata import version
from math import ceil
from pathlib import Path

import lightgbm as lgb
import numpy as np

from acoustik_emotion.audio import decode_request
from acoustik_emotion.features import FEATURE_NAMES, FEATURE_VERSION, extract_waveform

WINDOW_THRESHOLD_S = 5.0
WINDOW_DURATION_S = 2.5
SPECTRAL_FEATURE_NAMES = tuple(
    name for name in FEATURE_NAMES if name.startswith(("mfcc", "spectral_"))
)


def inference_windows(y, sr):
    if len(y) <= WINDOW_THRESHOLD_S * sr:
        yield y
        return

    size = round(WINDOW_DURATION_S * sr)
    count = ceil(len(y) / size)
    # При остатке распределяем перекрытие по окнам, чтобы сохранить конец записи.
    for i in range(count):
        start = i * (len(y) - size) // (count - 1)
        yield y[start : start + size]


def aggregate_window_probabilities(probabilities, rms_values):
    if len(probabilities) == 1:
        return np.asarray(probabilities[0])

    rms = np.asarray(rms_values, dtype=float)
    weights = np.sqrt(np.where(np.isfinite(rms) & (rms > 0), rms, 0.0))
    if weights.sum() == 0:
        return np.mean(probabilities, axis=0)
    return np.average(probabilities, axis=0, weights=weights)


class Predictor:
    def __init__(self, model_dir):
        root = Path(model_dir)
        meta = json.loads((root / "metadata.json").read_text())
        content = (root / "model.txt.gz").read_bytes()
        if hashlib.sha256(content).hexdigest() != meta["model_sha256"]:
            raise ValueError("model checksum mismatch")
        if meta["librosa_version"] != version("librosa"):
            raise ValueError("librosa version mismatch")
        self.columns = meta["feature_names"]
        if meta["feature_version"] != FEATURE_VERSION or self.columns != FEATURE_NAMES + [
            "pitch_missing"
        ]:
            raise ValueError("feature schema mismatch")
        self.medians = np.array([meta["medians"][c] for c in self.columns])
        if not np.isfinite(self.medians).all():
            raise ValueError("invalid medians")
        self.classes = meta["classes"]
        self.version = meta["model_version"]
        self.model = lgb.Booster(model_str=gzip.decompress(content).decode())
        if self.model.feature_name() != self.columns:
            raise ValueError("model feature order mismatch")

    def predict_features(self, features):
        row = dict(features)
        row["pitch_missing"] = int(not np.isfinite(row["pitch_mean_hz"]))
        x = np.array([row[c] for c in self.columns], dtype=float)
        x = np.where(np.isfinite(x), x, self.medians)
        p = np.asarray(self.model.predict(x.reshape(1, -1), num_threads=1)[0])
        if p.ndim == 0:
            p = np.array([1 - p, p])
        if len(p) != len(self.classes) or not np.isfinite(p).all():
            raise ValueError("invalid prediction")
        return p

    def predict_audio(self, body):
        y, sr = decode_request(body)
        predictions = []
        rms_values = []
        missing_pitch = False
        missing_spectral = False
        for window in inference_windows(y, sr):
            features = extract_waveform(window, sr)
            predictions.append(self.predict_features(features))
            rms_values.append(features["rms_mean"])
            if not np.isfinite(features["pitch_mean_hz"]):
                missing_pitch = True
            if any(not np.isfinite(features[name]) for name in SPECTRAL_FEATURE_NAMES):
                missing_spectral = True
        p = aggregate_window_probabilities(predictions, rms_values)
        warnings = ["pitch_missing_imputed"] if missing_pitch else []
        if missing_spectral:
            warnings.append("spectral_features_missing_imputed")
        return {
            "emotion": self.classes[int(np.argmax(p))],
            "probabilities": dict(zip(self.classes, p.tolist(), strict=True)),
            "duration_s": round(len(y) / sr, 4),
            "model_version": self.version,
            "feature_version": FEATURE_VERSION,
            "warnings": warnings,
            "text_emotion": {"status": "stub", "value": None},
            "stress": {"status": "stub", "value": None},
        }
