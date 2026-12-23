"""Контракт сервиса, отказ при некорректном аудио и загрузка артефакта."""

import io
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from acoustik_emotion.api import create_app
from acoustik_emotion.features import FEATURE_NAMES, extract_waveform
from acoustik_emotion.predictor import Predictor


def wav_bytes(duration=1.0, frequency=220, sr=16000, silent=False):
    t = np.arange(int(sr * duration)) / sr
    y = np.zeros_like(t) if silent else 0.1 * np.sin(2 * np.pi * frequency * t)
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class FakePredictor:
    version = "test"

    def predict_audio(self, body):
        return {
            "emotion": "neutral",
            "probabilities": {"neutral": 1.0},
            "model_version": self.version,
            "stress": {"status": "stub", "value": None},
        }


@pytest.fixture
def client():
    with TestClient(create_app(predictor=FakePredictor())) as value:
        yield value


def test_readiness_without_artifact(tmp_path):
    with TestClient(create_app(model_dir=tmp_path)) as client:
        assert client.get("/healthz").status_code == 200
        assert client.get("/readyz").status_code == 503
        assert (
            client.post(
                "/v1/predict", content=wav_bytes(), headers={"Content-Type": "audio/wav"}
            ).status_code
            == 503
        )


def test_valid_request(client):
    response = client.post(
        "/v1/predict", content=wav_bytes(), headers={"Content-Type": "audio/wav"}
    )
    assert response.status_code == 200
    assert response.json()["stress"] == {"status": "stub", "value": None}


def test_body_limit(client):
    response = client.post(
        "/v1/predict", content=b"x" * (6 * 1024 * 1024 + 1), headers={"Content-Type": "audio/wav"}
    )
    assert response.status_code == 413


def test_openapi_documents_wav(client):
    schema = client.get("/openapi.json").json()
    body = schema["paths"]["/v1/predict"]["post"]["requestBody"]
    assert body["required"] is True
    assert body["content"]["audio/wav"]["schema"]["format"] == "binary"


def test_content_type(client):
    assert client.post("/v1/predict", content=b"bad").status_code == 415


def test_bounded_concurrency():
    entered, finish = Event(), Event()

    class Blocking(FakePredictor):
        def predict_audio(self, body):
            entered.set()
            finish.wait(10)
            return super().predict_audio(body)

    with (
        TestClient(create_app(predictor=Blocking(), max_inflight=1)) as client,
        ThreadPoolExecutor() as pool,
    ):
        first = pool.submit(
            client.post,
            "/v1/predict",
            content=wav_bytes(),
            headers={"Content-Type": "audio/wav"},
        )
        assert entered.wait(5)
        try:
            second = client.post(
                "/v1/predict", content=wav_bytes(), headers={"Content-Type": "audio/wav"}
            )
            assert second.status_code == 429
            assert client.get("/healthz").status_code == 200
        finally:
            finish.set()
        assert first.result().status_code == 200


def test_feature_schema_and_missing_pitch():
    features = extract_waveform(np.zeros(16000, dtype=np.float32), 16000)
    assert list(features) == FEATURE_NAMES
    assert np.isnan(features["pitch_mean_hz"])
    assert features["voiced_fraction"] == 0


@pytest.mark.parametrize(
    "body,code",
    [
        (b"bad wav", "invalid_audio"),
        (wav_bytes(duration=0.1), "duration_out_of_range"),
        (wav_bytes(duration=30.1), "duration_out_of_range"),
        (wav_bytes(silent=True), "no_signal"),
    ],
)
def test_audio_validation(body, code):
    from acoustik_emotion.audio import AudioError, decode_request

    with pytest.raises(AudioError, match=code):
        decode_request(body)


def test_model_roundtrip(tmp_path):
    import lightgbm as lgb
    import pandas as pd

    from acoustik_emotion.artifact import save_artifact

    rng = np.random.default_rng(42)
    columns = FEATURE_NAMES + ["pitch_missing"]
    x = pd.DataFrame(rng.normal(size=(120, len(columns))), columns=columns)
    y = np.where(x.rms_mean > 0, "anger", "neutral")
    model = lgb.LGBMClassifier(n_estimators=5, min_child_samples=5, n_jobs=1, verbosity=-1)
    model.fit(x, y)
    save_artifact(model, columns, x.median(), tmp_path, "test-data")
    predictor = Predictor(tmp_path)
    assert np.allclose(
        predictor.predict_features(x.iloc[0].to_dict()), model.predict_proba(x.iloc[:1])[0]
    )
    missing = x.iloc[0].to_dict()
    missing["pitch_mean_hz"] = float("nan")
    assert np.isfinite(predictor.predict_features(missing)).all()
    import json

    metadata_path = tmp_path / "metadata.json"
    original_metadata = metadata_path.read_text()
    metadata = json.loads(original_metadata)
    metadata["librosa_version"] = "incompatible"
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="librosa version mismatch"):
        Predictor(tmp_path)
    metadata_path.write_text(original_metadata)
    (tmp_path / "model.txt.gz").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        Predictor(tmp_path)


@pytest.mark.parametrize(
    "duration,window_lengths",
    [(5.0, [5.0]), (5.01, [2.5] * 3), (10.0, [2.5] * 4), (30.0, [2.5] * 12)],
)
def test_predict_audio_averages_fixed_windows(duration, window_lengths):
    class WindowPredictor(Predictor):
        def __init__(self):
            self.classes = ["neutral", "happy"]
            self.version = "test"
            self.durations = []

        def predict_features(self, features):
            self.durations.append(features["duration_s"])
            return np.array([0.75, 0.25] if len(self.durations) == 1 else [0.25, 0.75])

    predictor = WindowPredictor()
    result = predictor.predict_audio(wav_bytes(duration=duration))
    neutral = 0.25 + 0.5 / len(window_lengths)
    assert predictor.durations == window_lengths
    assert result["duration_s"] == duration
    assert result["probabilities"] == pytest.approx(
        {"neutral": neutral, "happy": 1 - neutral}, abs=1e-4
    )
    assert result["emotion"] == ("neutral" if duration <= 5 else "happy")


def test_partial_window_keeps_end_of_recording():
    from acoustik_emotion.predictor import inference_windows

    samples = np.arange(80200)
    windows = list(inference_windows(samples, sr=16000))

    assert windows[0][0] == samples[0]
    assert windows[-1][-1] == samples[-1]
    assert all(len(window) == 40000 for window in windows)
    assert all(right[0] <= left[-1] + 1 for left, right in zip(windows, windows[1:], strict=False))


def test_silent_windows_do_not_drown_out_quiet_speech():
    class QuietSpeechPredictor(Predictor):
        def __init__(self):
            self.classes = ["neutral", "happy"]
            self.version = "test"

        def predict_features(self, features):
            if features["rms_mean"] > 0:
                return np.array([0.85, 0.15])
            return np.array([0.1, 0.9])

    sr = 16000
    t = np.arange(int(sr * 2.5)) / sr
    quiet = 0.001 * np.sin(2 * np.pi * 220 * t)
    data = np.concatenate([quiet, np.zeros(len(quiet) * 3)])
    buf = io.BytesIO()
    sf.write(buf, data, sr, format="WAV", subtype="PCM_16")
    result = QuietSpeechPredictor().predict_audio(buf.getvalue())

    assert result["emotion"] == "neutral"
    assert result["probabilities"] == pytest.approx({"neutral": 0.85, "happy": 0.15})


def test_spectral_failure_is_reported_in_http_response(monkeypatch):
    import librosa

    class SpectralPredictor(Predictor):
        def __init__(self):
            self.classes = ["neutral", "happy"]
            self.version = "test"

        def predict_features(self, features):
            assert np.isnan(features["mfcc1_mean"])
            assert np.isnan(features["spectral_centroid_mean"])
            return np.array([0.85, 0.15])

    def fail_mfcc(**kwargs):
        raise RuntimeError("test extraction failure")

    monkeypatch.setattr(librosa.feature, "mfcc", fail_mfcc)
    with TestClient(create_app(predictor=SpectralPredictor())) as client:
        response = client.post(
            "/v1/predict", content=wav_bytes(), headers={"Content-Type": "audio/wav"}
        )
    assert response.status_code == 200
    assert "spectral_features_missing_imputed" in response.json()["warnings"]
