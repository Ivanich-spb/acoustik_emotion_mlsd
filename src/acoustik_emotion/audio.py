"""Проверка WAV и декодирование тем же способом, что при обучении."""

import io
import subprocess

import numpy as np
import soundfile as sf

MAX_BYTES = 6 * 1024 * 1024
MIN_DURATION = 0.5
MAX_DURATION = 30.0


class AudioError(ValueError):
    """Код ошибки без исходного аудио и служебных путей."""


def decode_request(body):
    if not body or len(body) > MAX_BYTES:
        raise AudioError("invalid_size")
    try:
        info = sf.info(io.BytesIO(body))
    except (RuntimeError, ValueError) as exc:
        raise AudioError("invalid_audio") from exc
    if info.format not in {"WAV", "WAVEX"}:
        raise AudioError("wav_required")
    if info.channels not in (1, 2) or not 8000 <= info.samplerate <= 48000:
        raise AudioError("unsupported_audio_format")
    if not MIN_DURATION <= info.duration <= MAX_DURATION:
        raise AudioError("duration_out_of_range")
    try:
        result = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-protocol_whitelist",
                "pipe",
                "-i",
                "pipe:0",
                "-t",
                "30.001",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "wav",
                "pipe:1",
            ],
            input=body,
            capture_output=True,
            timeout=15,
            check=True,
        )
        y, sr = sf.read(io.BytesIO(result.stdout))
    except (subprocess.SubprocessError, RuntimeError, ValueError) as exc:
        raise AudioError("decode_failed") from exc
    if not MIN_DURATION <= len(y) / sr <= MAX_DURATION:
        raise AudioError("duration_out_of_range")
    if not np.isfinite(y).all():
        raise AudioError("invalid_samples")
    if np.max(np.abs(y)) < 1e-7:
        raise AudioError("no_signal")
    return y.astype(np.float32), sr
