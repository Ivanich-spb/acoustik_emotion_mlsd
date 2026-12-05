"""Извлечение акустических признаков из CREMA-D.

Ожидает локальный чек-аут CREMA-D и считает признаки без промежуточного
сохранения WAV на диск (декодирование через ffmpeg-pipe). Подходит и папка
VideoFlash (*.flv), и папка AudioWAV (*.wav) из официального репозитория -
скрипт сам определяет, какие файлы там лежат.

Пример запуска:
    python scripts/extract_crema_acoustic_features.py \\
        --raw-dir /path/to/CREMA-D/AudioWAV \\
        --out-dir data/raw/crema_dev_server --limit 50

Требует extras: pip install -e ".[audio]"
"""

import argparse
import concurrent.futures as cf
import io
import json
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from acoustik_emotion.features import extract_waveform

EMOTION_MAP = {
    "ANG": "anger",
    "DIS": "disgust",
    "FEA": "fear",
    "HAP": "happy",
    "NEU": "neutral",
    "SAD": "sad",
}
LEVEL_MAP = {"LO": "low", "MD": "medium", "HI": "high", "XX": "unspecified"}
FNAME_RE = re.compile(r"^(\d+)_([A-Z]{3})_([A-Z]{3})_([A-Z]{2})$")


def decode_wav(path: Path):
    p = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", "16000", "-f", "wav", "-"],
        capture_output=True,
    )
    if p.returncode != 0 or not p.stdout:
        raise RuntimeError(p.stderr.decode("utf-8", "ignore")[:300])
    y, sr = sf.read(io.BytesIO(p.stdout))
    return y.astype(np.float32), sr


def extract_one(path: Path):
    stem = path.stem
    m = FNAME_RE.match(stem)
    if not m:
        return None
    actor_id, sentence_code, emo_code, level_code = m.groups()
    try:
        y, sr = decode_wav(path)
    except Exception as e:  # noqa: BLE001
        return {"file": stem, "error": str(e)[:200]}

    duration = len(y) / sr
    if duration < 0.05:
        return {"file": stem, "error": "too_short"}

    return {
        "file": stem,
        "actor_id": actor_id,
        "sentence_code": sentence_code,
        "emotion_code": emo_code,
        "emotion": EMOTION_MAP.get(emo_code, emo_code),
        "level_code": level_code,
        "level": LEVEL_MAP.get(level_code, level_code),
        **extract_waveform(y, sr),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--raw-dir", required=True, type=Path, help="Папка с *.flv/*.mp4/*.wav CREMA-D"
    )
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    files = (
        sorted(args.raw_dir.glob("*.flv"))
        or sorted(args.raw_dir.glob("*.mp4"))
        or sorted(args.raw_dir.glob("*.wav"))
    )
    if args.limit:
        files = files[: args.limit]
    print(f"Processing {len(files)} files with {args.workers} workers...", flush=True)

    t0 = time.time()
    rows, errors = [], []
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, res in enumerate(ex.map(extract_one, files)):
            if res is None:
                continue
            (errors if "error" in res else rows).append(res)
            if (i + 1) % 500 == 0:
                print(f"  {i + 1}/{len(files)} done, elapsed={time.time() - t0:.0f}s", flush=True)

    pd.DataFrame(rows).to_csv(args.out_dir / "crema_acoustic_features.csv", index=False)
    with open(args.out_dir / "errors.json", "w") as f:
        json.dump(errors, f, indent=2)
    print(f"DONE. rows={len(rows)} errors={len(errors)} total_time={time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
