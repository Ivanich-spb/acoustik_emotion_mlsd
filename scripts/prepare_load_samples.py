"""Подготовить открытые CREMA-D примеры для HTTP-нагрузки; аудио остаётся локально."""

import argparse
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(args.raw_dir.glob("*.flv")) or sorted(args.raw_dir.glob("*.wav"))
    chosen = []
    for emotion in ("ANG", "DIS", "FEA", "HAP", "NEU", "SAD"):
        chosen.extend([p for p in paths if f"_{emotion}_" in p.stem][:2])
    if len(chosen) != 12:
        raise ValueError("Нужно хотя бы два файла каждого из шести классов CREMA-D")
    for i, source in enumerate(chosen):
        target = args.out_dir / f"sample_{i:02d}.wav"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-i",
                str(source),
                "-ac",
                "1",
                "-ar",
                "16000",
                str(target),
            ],
            check=True,
        )
    y, sr = sf.read(args.out_dir / "sample_00.wav")
    for directory, seconds in (
        ("boundary_sample", 5),
        ("medium_sample", 10),
        ("long_sample", 30),
    ):
        target_dir = args.out_dir.parent / directory
        target_dir.mkdir(exist_ok=True)
        target = np.tile(y, int(seconds * sr / len(y)) + 1)[: seconds * sr]
        sf.write(target_dir / "sample.wav", target, sr)
    medium, sr = sf.read(args.out_dir.parent / "medium_sample" / "sample.wav")
    window = round(2.5 * sr)
    for start in range(window, len(medium), 2 * window):
        medium[start : start + window] = 0
    pause_dir = args.out_dir.parent / "pause_sample"
    pause_dir.mkdir(exist_ok=True)
    sf.write(pause_dir / "sample.wav", medium, sr)
    print("Prepared 12 short clips and tests of 5, 10 and 30 seconds, including pauses")


if __name__ == "__main__":
    main()
