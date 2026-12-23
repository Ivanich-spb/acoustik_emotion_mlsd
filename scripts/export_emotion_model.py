"""Обучить финальный LightGBM с настройками ДЗ №3 и сохранить артефакт инференса.

Это финальное обучение на доступной выборке, а не новая оценка качества.
Медианы пропусков сохраняются вместе с моделью и не пересчитываются на запросах.
"""

import argparse
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from acoustik_emotion.artifact import save_artifact
from acoustik_emotion.features import FEATURE_NAMES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-csv", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("reports/hw3/model_results.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("models/emotion"))
    args = parser.parse_args()
    df = pd.read_csv(args.features_csv)
    columns = FEATURE_NAMES + ["pitch_missing"]
    df["pitch_missing"] = (~np.isfinite(df.pitch_mean_hz)).astype(int)
    x = df[columns].replace([np.inf, -np.inf], np.nan)
    medians = x.median()
    if medians.isna().any():
        raise ValueError("В выборке есть полностью пустые признаки")
    params = json.loads(args.config.read_text())["main_lgbm_tuning"]["selected"]
    model = lgb.LGBMClassifier(
        **params,
        random_state=0,
        class_weight="balanced",
        n_jobs=2,
        verbosity=-1,
    )
    model.fit(x.fillna(medians), df.emotion)
    metadata = save_artifact(
        model,
        columns,
        medians,
        args.out_dir,
        hashlib.sha256(args.features_csv.read_bytes()).hexdigest(),
    )
    print(
        json.dumps(
            {
                "model_version": metadata["model_version"],
                "rows": len(df),
                "features": len(columns),
                "params": params,
            }
        )
    )


if __name__ == "__main__":
    main()
