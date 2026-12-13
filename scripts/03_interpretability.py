from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pfa.config import (  # noqa: E402
    CF2B_FEATURE,
    DEFAULT_DATA_PATH,
    FIGURES_DIR,
    MODELS_DIR,
    RANDOM_SEED,
    SUMMARY_DIR,
    TARGET,
)
from pfa.data import prepare_dataset  # noqa: E402
from pfa.modeling import grouped_holdout_indices, prediction_metrics  # noqa: E402
from pfa.plots import BLUE, SLATE, configure_style, save_figure  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Explain and stress-test the selected PFA model."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    return parser.parse_args()


def threshold_metrics(
    targets: np.ndarray, probabilities: np.ndarray
) -> pd.DataFrame:
    rows = []
    for threshold in np.round(np.arange(0.05, 0.96, 0.05), 2):
        predictions = (probabilities >= threshold).astype(int)
        precision = precision_score(targets, predictions, zero_division=0)
        recall = recall_score(targets, predictions, zero_division=0)
        f1 = f1_score(targets, predictions, zero_division=0)
        beta_squared = 4
        denominator = beta_squared * precision + recall
        f2 = (
            (1 + beta_squared) * precision * recall / denominator
            if denominator > 0
            else 0.0
        )
        rows.append(
            {
                "threshold": float(threshold),
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "f2": float(f2),
                "predicted_positive_rate": float(predictions.mean()),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    configure_style()

    bundle = prepare_dataset(args.data)
    frame = bundle.clean
    development, holdout = grouped_holdout_indices(frame, bundle.group_ids)
    model = joblib.load(MODELS_DIR / "selected_model.joblib")
    features = bundle.features
    x_test = frame.iloc[holdout][features]
    y_test = frame.iloc[holdout][TARGET].to_numpy()
    probabilities = model.predict_proba(x_test)[:, 1]

    # Select the operating threshold only from grouped out-of-fold development
    # predictions. The independent holdout is reserved for evaluation.
    development_frame = frame.iloc[development]
    development_targets = development_frame[TARGET].to_numpy()
    development_oof = np.zeros(len(development), dtype=float)
    threshold_splitter = StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=RANDOM_SEED
    )
    for train_index, valid_index in threshold_splitter.split(
        development_frame[features],
        development_targets,
        bundle.group_ids[development],
    ):
        fold_model = clone(model)
        fold_model.fit(
            development_frame.iloc[train_index][features],
            development_targets[train_index],
        )
        development_oof[valid_index] = fold_model.predict_proba(
            development_frame.iloc[valid_index][features]
        )[:, 1]

    importance = permutation_importance(
        model,
        x_test,
        y_test,
        scoring="average_precision",
        n_repeats=30,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    importance_table = (
        pd.DataFrame(
            {
                "feature": features,
                "permutation_importance_mean": importance.importances_mean,
                "permutation_importance_std": importance.importances_std,
            }
        )
        .sort_values("permutation_importance_mean", ascending=False)
        .reset_index(drop=True)
    )
    importance_table.to_csv(
        SUMMARY_DIR / "permutation_importance.csv", index=False
    )

    top = importance_table.head(12).sort_values("permutation_importance_mean")
    fig, ax = plt.subplots(figsize=(9.0, 5.8))
    ax.barh(
        top["feature"],
        top["permutation_importance_mean"],
        xerr=top["permutation_importance_std"],
        color="#2F6BFF",
        alpha=0.9,
        capsize=3,
    )
    ax.axvline(0, color="#425466", linewidth=1)
    ax.set_title("Permutation importance on the grouped holdout")
    ax.set_xlabel("Decrease in PR-AUC after permutation")
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR / "11_permutation_importance.png")

    sample_size = min(len(x_test), 800)
    explain_frame = x_test.sample(
        n=sample_size, random_state=RANDOM_SEED
    ).reset_index(drop=True)
    # The selected logistic model is the decision model. A random forest is
    # fitted as a high-capacity comparator so TreeSHAP can show nonlinear
    # sensitivity patterns without treating them as causal effects.
    sensitivity_model = RandomForestClassifier(
        n_estimators=600,
        max_features="sqrt",
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    sensitivity_model.fit(
        frame.iloc[development][features],
        frame.iloc[development][TARGET],
    )
    explainer = shap.TreeExplainer(sensitivity_model)
    explanation = explainer(explain_frame)
    if explanation.values.ndim == 3:
        class_index = list(sensitivity_model.classes_).index(1)
        explanation = shap.Explanation(
            values=explanation.values[:, :, class_index],
            base_values=explanation.base_values[:, class_index],
            data=explain_frame.to_numpy(),
            feature_names=features,
        )

    plt.figure(figsize=(9.2, 6.8))
    shap.plots.bar(explanation, max_display=15, show=False)
    plt.title("Mean absolute SHAP value by feature")
    plt.tight_layout()
    plt.savefig(
        FIGURES_DIR / "12_shap_global_importance.png",
        dpi=220,
        bbox_inches="tight",
    )
    plt.close()

    plt.figure(figsize=(10.0, 7.0))
    shap.plots.beeswarm(explanation, max_display=15, show=False)
    plt.title("SHAP distributions by feature")
    plt.tight_layout()
    plt.savefig(
        FIGURES_DIR / "13_shap_beeswarm.png",
        dpi=220,
        bbox_inches="tight",
    )
    plt.close()

    threshold_table = threshold_metrics(development_targets, development_oof)
    threshold_table.to_csv(
        SUMMARY_DIR / "development_oof_threshold_analysis.csv", index=False
    )
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    for column, color in [
        ("precision", "#2F6BFF"),
        ("recall", "#E05252"),
        ("f1", "#159A9C"),
        ("f2", "#8B6ACF"),
    ]:
        ax.plot(
            threshold_table["threshold"],
            threshold_table[column],
            marker="o",
            markersize=3,
            linewidth=1.8,
            color=color,
            label=column.upper(),
        )
    best_f2 = threshold_table.loc[threshold_table["f2"].idxmax()]
    holdout_at_threshold = prediction_metrics(
        y_test, probabilities, threshold=float(best_f2["threshold"])
    )
    ax.axvline(
        best_f2["threshold"],
        color="#E8A23D",
        linestyle="--",
        linewidth=1.5,
        label=f"Max-F2 threshold={best_f2['threshold']:.2f}",
    )
    ax.set_title("Threshold selection on grouped out-of-fold development data")
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Metric")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, ncol=2, fontsize=8)
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR / "14_threshold_tradeoffs.png")

    scaler = model.named_steps["scale"]
    classifier = model.named_steps["model"]
    coefficient_table = (
        pd.DataFrame(
            {
                "feature": features,
                "standardized_log_odds_coefficient": classifier.coef_[0],
            }
        )
        .sort_values("standardized_log_odds_coefficient")
        .reset_index(drop=True)
    )
    coefficient_table.to_csv(
        SUMMARY_DIR / "logistic_coefficients.csv", index=False
    )
    fig, ax = plt.subplots(figsize=(9.0, 6.2))
    colors = [
        "#E05252" if value > 0 else BLUE
        for value in coefficient_table["standardized_log_odds_coefficient"]
    ]
    ax.barh(
        coefficient_table["feature"],
        coefficient_table["standardized_log_odds_coefficient"],
        color=colors,
    )
    ax.axvline(0, color=SLATE, linewidth=1)
    ax.set_title("Logistic model coefficients after standardisation")
    ax.set_xlabel("Change in log-odds per one standard deviation")
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR / "15_logistic_coefficients.png")

    result = {
        "holdout_records": int(len(holdout)),
        "holdout_positive_rate": float(y_test.mean()),
        "holdout_pr_auc": float(average_precision_score(y_test, probabilities)),
        "best_f2_threshold": float(best_f2["threshold"]),
        "development_oof_best_f2": float(best_f2["f2"]),
        "development_oof_precision_at_best_f2": float(best_f2["precision"]),
        "development_oof_recall_at_best_f2": float(best_f2["recall"]),
        "holdout_at_selected_threshold": holdout_at_threshold,
        "top_permutation_features": importance_table.head(10).to_dict(
            orient="records"
        ),
        "cf2b_rank": int(
            np.flatnonzero(importance_table["feature"].eq(CF2B_FEATURE))[0] + 1
        ),
        "scaler_feature_count": int(len(scaler.mean_)),
    }
    (SUMMARY_DIR / "interpretability_results.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print("Interpretability complete.")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

