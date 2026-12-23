"""Сравнить прогноз по записи целиком и по окнам на отложенных актёрах CREMA-D."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from extract_crema_acoustic_features import decode_wav
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

from acoustik_emotion.features import FEATURE_NAMES, extract_waveform
from acoustik_emotion.predictor import (
    WINDOW_DURATION_S,
    WINDOW_THRESHOLD_S,
    aggregate_window_probabilities,
    inference_windows,
)

VARIANTS = {
    "short_original": ("short_original", False),
    "10s_full": ("10s_full", False),
    "10s_windows": ("10s_windows", False),
    "10s_weighted": ("10s_windows", True),
    "30s_full": ("30s_full", False),
    "30s_windows": ("30s_windows", False),
    "30s_weighted": ("30s_windows", True),
    "10s_pause_windows": ("10s_pause_windows", False),
    "10s_pause_weighted": ("10s_pause_windows", True),
    "30s_pause_windows": ("30s_pause_windows", False),
    "30s_pause_weighted": ("30s_pause_windows", True),
}
COLUMNS = FEATURE_NAMES + ["pitch_missing"]


def feature_table(records):
    df = pd.DataFrame(records)
    df["pitch_missing"] = (~np.isfinite(df.pitch_mean_hz)).astype(int)
    return df[COLUMNS].replace([np.inf, -np.inf], np.nan)


@lru_cache(maxsize=1)
def silence_features(sr):
    return extract_waveform(np.zeros(round(WINDOW_DURATION_S * sr), dtype=np.float32), sr)


def extract_case(paths):
    parts = []
    total_samples = 0
    for path in paths:
        samples, sr = decode_wav(path)
        parts.append(samples)
        total_samples += len(samples)
        if total_samples >= 30 * sr:
            break
    if total_samples < 30 * sr:
        raise ValueError("Для составной записи нужно 30 секунд исходной речи")
    long = np.concatenate(parts)[: 30 * sr]
    medium = long[: 10 * sr]
    features = {
        "short_original": [extract_waveform(parts[0], sr)],
        "10s_full": [extract_waveform(medium, sr)],
        "30s_full": [extract_waveform(long, sr)],
        "30s_windows": [extract_waveform(w, sr) for w in inference_windows(long, sr)],
    }
    # Для 10 секунд окна совпадают с первыми четырьмя окнами 30-секундного входа.
    features["10s_windows"] = features["30s_windows"][: round(10 / WINDOW_DURATION_S)]
    # Половину окон заменяем цифровой тишиной, сохраняя исходную длительность и метку.
    for duration in ("10s", "30s"):
        features[f"{duration}_pause_windows"] = [
            silence_features(sr) if i % 2 else row
            for i, row in enumerate(features[f"{duration}_windows"])
        ]
    return features


def choose_cases(validation, audio_paths, rng, actors_per_fold, classes):
    clips = validation[validation.duration_s.between(0.5, 5)]
    groups = clips.groupby(["actor_id", "emotion"], sort=True)
    lengths = groups.duration_s.sum().unstack().reindex(columns=classes).fillna(0)
    eligible = lengths.index[(lengths >= 30.1).all(axis=1)]
    if not len(eligible):
        raise ValueError("В фолде нет актёров с достаточным количеством записей")
    actors = rng.permutation(eligible)[:actors_per_fold]
    jobs, labels = [], []
    for actor in actors:
        for label in classes:
            rows = groups.get_group((actor, label)).sort_values("file")
            stems = rng.permutation(rows.file.to_numpy())
            jobs.append([audio_paths[stem] for stem in stems])
            labels.append(label)
    return jobs, labels, len(actors)


def evaluate(args):
    df = pd.read_csv(args.features_csv)
    x = feature_table(df)
    classes = sorted(df.emotion.unique())
    config = json.loads(args.config.read_text())
    outer_folds = config["main_lgbm_tuning"]["outer_folds"]
    audio_paths = {
        path.stem: path
        for path in sorted(args.audio_dir.iterdir())
        if path.suffix.lower() in {".wav", ".flv", ".mp4"}
    }
    rng = np.random.default_rng(args.seed)
    fold_results = []
    all_labels = []
    all_predictions = {name: [] for name in VARIANTS}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        splits = GroupKFold(config["n_splits"]).split(x, df.emotion, df.actor_id)
        for (train, validation), fold_config in zip(splits, outer_folds, strict=True):
            params = fold_config["selected"]
            medians = x.iloc[train].median()
            model = lgb.LGBMClassifier(
                **params, random_state=0, class_weight="balanced", n_jobs=1, verbosity=-1
            )
            model.fit(x.iloc[train].fillna(medians), df.emotion.iloc[train])
            jobs, labels, actor_count = choose_cases(
                df.iloc[validation], audio_paths, rng, args.actors_per_fold, classes
            )
            case_features = list(pool.map(extract_case, jobs))
            actor_scores = {
                "actors": actor_count,
                "cases": len(labels),
                "selected": params,
                "macro_f1": {},
            }
            for name, (source, weighted) in VARIANTS.items():
                cases = [features[source] for features in case_features]
                flat = [row for case in cases for row in case]
                p = model.predict_proba(feature_table(flat).fillna(medians))
                boundaries = np.cumsum([len(case) for case in cases])[:-1]
                predictions = []
                for batch, case in zip(np.split(p, boundaries), cases, strict=True):
                    if weighted:
                        probabilities = aggregate_window_probabilities(
                            batch, [row["rms_mean"] for row in case]
                        )
                    else:
                        probabilities = batch.mean(axis=0)
                    predictions.append(model.classes_[probabilities.argmax()])
                actor_scores["macro_f1"][name] = f1_score(
                    labels, predictions, labels=classes, average="macro"
                )
                all_predictions[name].extend(predictions)
            all_labels.extend(labels)
            fold_results.append(actor_scores)
            print(json.dumps(actor_scores), flush=True)

    result = {
        "seed": args.seed,
        "actors_per_fold_limit": args.actors_per_fold,
        "actors": sum(fold["actors"] for fold in fold_results),
        "cases_per_variant": len(all_labels),
        "threshold_s": WINDOW_THRESHOLD_S,
        "window_s": WINDOW_DURATION_S,
        "window_weights": "sqrt(rms_mean)",
        "pause_scenario": "every second window replaced with digital silence",
        "params_source": "nested outer fold selections",
        "folds": fold_results,
        "pooled_macro_f1": {
            name: f1_score(all_labels, pred, labels=classes, average="macro")
            for name, pred in all_predictions.items()
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["pooled_macro_f1"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-csv", type=Path, required=True)
    parser.add_argument("--audio-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("reports/hw3/model_results.json"))
    parser.add_argument(
        "--out", type=Path, default=Path("reports/hw4/window_weighted_quality.json")
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--actors-per-fold", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1 or args.actors_per_fold < 1:
        parser.error("Нужен хотя бы один рабочий процесс и один актёр на фолд")
    evaluate(args)


if __name__ == "__main__":
    main()
