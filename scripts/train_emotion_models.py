"""Обучение и валидация baseline- и основной модели эмоций по аудиоканалу (ДЗ №3, Этап 2).

Вход - потабличные акустические признаки CREMA-D (см. extract_crema_acoustic_features.py:
базовые признаки + MFCC, спектральные статистики, перцентили pitch), выход - метрики по
фолдам, важность признаков и confusion matrix основной модели (LightGBM), а также
иллюстративная проверка baseline-агрегации (п. 3.2 дизайн-документа) на суррогатной
бинарной метке "высокий/низкий arousal" вместо недоступной реальной экспертной разметки.
"""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Колонки-метаданные файла - не признаки для модели.
NON_FEATURE_COLS = {
    "file",
    "actor_id",
    "sentence_code",
    "emotion_code",
    "emotion",
    "level_code",
    "level",
}

# Небольшая сетка для подбора LightGBM - специально узкая: 7442 строк на 91 группу
# (спикера) не оправдывают широкий перебор, риск подогнать валидацию растёт быстрее,
# чем польза от более тонкой сетки.
LGBM_SEARCH_SPACE = [
    {"n_estimators": 200, "learning_rate": 0.1},
    {"n_estimators": 300, "learning_rate": 0.1},
    {"n_estimators": 200, "learning_rate": 0.2},
    {"n_estimators": 300, "learning_rate": 0.05},
    {"n_estimators": 500, "learning_rate": 0.05},
]

# Группировка по arousal из EDA (docs/eda_report.md, раздел 2): anger/happy/fear -
# высокий pitch и энергия, мало пауз; sad/neutral - низкий pitch и энергия, много пауз.
# disgust исключён - его arousal по EDA неоднозначен.
HIGH_AROUSAL = {"anger", "fear", "happy"}
LOW_AROUSAL = {"sad", "neutral"}


def load_features(path):
    df = pd.read_csv(path)
    df["pitch_missing"] = (~np.isfinite(df["pitch_mean_hz"])).astype(int)
    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    return df, feature_cols


def impute_fold(train, validation):
    medians = train.median()
    if medians.isna().any():
        raise ValueError("В обучающей части есть полностью пустые признаки")
    return train.fillna(medians), validation.fillna(medians)


def evaluate(model, x, y, groups, n_splits):
    cv = GroupKFold(n_splits=n_splits)
    fold_scores = []
    oof_pred = np.empty(len(y), dtype=object)
    for train_idx, test_idx in cv.split(x, y, groups):
        train, test = impute_fold(x.iloc[train_idx], x.iloc[test_idx])
        model.fit(train, y.iloc[train_idx])
        pred = model.predict(test)
        oof_pred[test_idx] = pred
        fold_scores.append(f1_score(y.iloc[test_idx], pred, average="macro"))
    return np.array(fold_scores), oof_pred


def make_lgbm(params):
    return lgb.LGBMClassifier(
        random_state=0, class_weight="balanced", verbose=-1, n_jobs=2, **params
    )


def select_lgbm_config(x, y, groups, n_splits):
    """Подбор параметров по macro-F1 на групповых фолдах обучающей части."""
    log = []
    for params in LGBM_SEARCH_SPACE:
        scores, _ = evaluate(make_lgbm(params), x, y, groups, n_splits)
        log.append(
            {
                **params,
                "macro_f1_mean": float(scores.mean()),
                "macro_f1_std": float(scores.std()),
            }
        )
    best = max(log, key=lambda row: row["macro_f1_mean"])
    return {key: best[key] for key in LGBM_SEARCH_SPACE[0]}, log


def evaluate_nested_lgbm(x, y, groups, n_splits, inner_splits):
    scores = []
    oof_pred = np.empty(len(y), dtype=object)
    selected = []
    for train_idx, test_idx in GroupKFold(n_splits).split(x, y, groups):
        train_x, train_y = x.iloc[train_idx], y.iloc[train_idx]
        params, log = select_lgbm_config(train_x, train_y, groups.iloc[train_idx], inner_splits)
        train, test = impute_fold(train_x, x.iloc[test_idx])
        model = make_lgbm(params)
        model.fit(train, train_y)
        pred = model.predict(test)
        oof_pred[test_idx] = pred
        score = f1_score(y.iloc[test_idx], pred, average="macro")
        scores.append(score)
        selected.append({"selected": params, "search_space": log})
        print(f"Outer fold {len(scores)}: macro-F1={score:.4f}, {params}", flush=True)
    return np.array(scores), oof_pred, selected


def weighted_aggregation_score(df):
    """Baseline-агрегация из Этапа 2/4: взвешенное правило по нормализованным признакам."""

    def z(col):
        return (df[col] - df[col].mean()) / df[col].std()

    return z("pitch_mean_hz") + z("rms_mean") - z("silence_ratio")


def plot_confusion_matrix(y_true, y_pred, labels, out_path):
    fig, ax = plt.subplots(figsize=(6, 5))
    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(
        ax=ax, cmap="Blues", values_format=".2f", colorbar=False
    )
    ax.set_title("Main-модель: confusion matrix (out-of-fold, доли по строке)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def illustrative_pilot_correlation(df):
    mask = df["emotion"].isin(HIGH_AROUSAL | LOW_AROUSAL)
    sub = df.loc[mask].copy()
    sub["arousal_binary"] = sub["emotion"].isin(HIGH_AROUSAL).astype(int)
    sub["agg_score"] = weighted_aggregation_score(sub)
    corr, p_value = spearmanr(sub["agg_score"], sub["arousal_binary"])
    return {
        "n": int(mask.sum()),
        "excluded_emotion": "disgust (arousal неоднозначен по EDA)",
        "spearman_r": float(corr),
        "p_value": float(p_value),
        "note": (
            "Иллюстративная проверка на CREMA-D: бинарная метка "
            "высокий/низкий arousal использована как суррогат экспертной оценки "
            "за отсутствием реальной разметки. Не является порогом для прод-пилота."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features-csv",
        default="data/raw/crema_dev_server/crema_acoustic_features.csv",
    )
    parser.add_argument("--out-dir", default="reports/hw3")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--inner-splits", type=int, default=3)
    args = parser.parse_args()
    if args.n_splits < 2 or args.inner_splits < 2:
        parser.error("Для валидации нужно хотя бы два фолда")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df, feature_cols = load_features(args.features_csv)
    x = df[feature_cols]
    y = df["emotion"]
    groups = df["actor_id"]

    baseline = Pipeline(
        [
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]
    )
    baseline_scores, baseline_pred = evaluate(baseline, x, y, groups, args.n_splits)
    main_scores, main_pred, outer_tuning = evaluate_nested_lgbm(
        x, y, groups, args.n_splits, args.inner_splits
    )
    # Выбор параметров для финального обучения на всей доступной выборке.
    selected_params, lgbm_tuning_log = select_lgbm_config(x, y, groups, args.inner_splits)
    final_x, _ = impute_fold(x, x)
    main_model_fitted = make_lgbm(selected_params).fit(final_x, y)

    labels = sorted(y.unique())
    results = {}
    per_class_f1 = {}
    for name, scores, oof_pred in [
        ("baseline_logreg", baseline_scores, baseline_pred),
        ("main_lgbm", main_scores, main_pred),
    ]:
        results[name] = {
            "macro_f1_mean": float(scores.mean()),
            "macro_f1_std": float(scores.std()),
            "fold_scores": [float(s) for s in scores],
        }
        per_class_f1[name] = f1_score(y, oof_pred, labels=labels, average=None)
    plot_confusion_matrix(y, main_pred, labels, out_dir / "main_model_confusion_matrix.png")

    per_class_df = pd.DataFrame(per_class_f1, index=labels)
    per_class_df.index.name = "emotion"
    per_class_df.to_csv(out_dir / "per_class_f1.csv")

    importance_df = pd.DataFrame(
        {"feature": feature_cols, "importance": main_model_fitted.feature_importances_}
    ).sort_values("importance", ascending=False)
    importance_df.to_csv(out_dir / "main_model_feature_importance.csv", index=False)

    results["main_lgbm_tuning"] = {
        "search_space": lgbm_tuning_log,
        "selected": selected_params,
        "outer_folds": outer_tuning,
        "inner_splits": args.inner_splits,
    }
    # Описательная проверка агрегации использует всю выборку отдельно от CV.
    results["illustrative_pilot_correlation"] = illustrative_pilot_correlation(
        df.fillna(x.median())
    )
    results["n_samples"] = int(len(df))
    results["n_speakers"] = int(groups.nunique())
    results["n_features"] = len(feature_cols)
    results["n_splits"] = args.n_splits

    out_path = out_dir / "model_results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
