from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import (
    StratifiedGroupKFold,
    StratifiedKFold,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pfa.config import (  # noqa: E402
    CF2B_FEATURE,
    DEFAULT_DATA_PATH,
    FIGURES_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
    RANDOM_SEED,
    SUMMARY_DIR,
    TARGET,
)
from pfa.data import prepare_dataset  # noqa: E402
from pfa.modeling import (  # noqa: E402
    build_model_specs,
    fit_holdout_models,
    grouped_holdout_indices,
    run_cross_validation,
    run_ordered_backtests,
    summarize_metrics,
)
from pfa.plots import (  # noqa: E402
    comparison_metric_chart,
    configure_style,
    holdout_model_curves,
    ordered_backtest_chart,
    primary_confusion_matrix,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare PFA defect classifiers.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for directory in (FIGURES_DIR, SUMMARY_DIR, PROCESSED_DIR, MODELS_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    bundle = prepare_dataset(args.data)
    specs = build_model_specs(bundle)
    frame = bundle.clean
    y = frame[TARGET].to_numpy()
    development, holdout = grouped_holdout_indices(frame, bundle.group_ids)

    split_table = frame.copy()
    split_table["group_id"] = bundle.group_ids
    split_table["ordered_block"] = bundle.ordered_blocks
    split_table["split"] = "unused"
    split_table.iloc[development, split_table.columns.get_loc("split")] = "development"
    split_table.iloc[holdout, split_table.columns.get_loc("split")] = "holdout"
    split_table.to_csv(PROCESSED_DIR / "modelling_splits.csv", index=False)

    all_fold_metrics = []
    prediction_rows = []
    for spec in specs:
        random_metrics, random_predictions = run_cross_validation(
            spec=spec,
            frame=frame.iloc[development],
            groups=None,
            splitter=StratifiedKFold(
                n_splits=5, shuffle=True, random_state=RANDOM_SEED
            ),
            validation_name="random_cv",
        )
        grouped_metrics, grouped_predictions = run_cross_validation(
            spec=spec,
            frame=frame.iloc[development],
            groups=bundle.group_ids[development],
            splitter=StratifiedGroupKFold(
                n_splits=5, shuffle=True, random_state=RANDOM_SEED
            ),
            validation_name="grouped_cv",
        )
        all_fold_metrics.extend([random_metrics, grouped_metrics])
        prediction_rows.extend(random_predictions + grouped_predictions)

    fold_metrics = pd.concat(all_fold_metrics, ignore_index=True)
    holdout_metrics, holdout_predictions, fitted_models = fit_holdout_models(
        specs, frame, development, holdout
    )
    ordered_metrics = run_ordered_backtests(
        specs, frame, bundle.ordered_blocks
    )
    metrics = pd.concat(
        [fold_metrics, holdout_metrics, ordered_metrics], ignore_index=True
    )
    summary = summarize_metrics(metrics)

    metrics.to_csv(SUMMARY_DIR / "model_metrics_all.csv", index=False)
    summary.to_csv(SUMMARY_DIR / "model_metrics_summary.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(
        PROCESSED_DIR / "cross_validation_predictions.csv", index=False
    )

    candidates = summary[
        summary["validation"].eq("grouped_cv")
        & summary["category"].isin(["interpretable", "main_model"])
    ].copy()
    ordered_median = (
        metrics[
            metrics["validation"].eq("ordered_backtest")
            & metrics["model"].isin(candidates["model"])
        ]
        .groupby("model", as_index=False)["pr_auc"]
        .median()
        .rename(columns={"pr_auc": "ordered_pr_auc_median"})
    )
    candidates = candidates.merge(ordered_median, on="model", how="left")
    best_grouped = float(candidates["pr_auc_mean"].max())
    eligible = candidates[
        candidates["pr_auc_mean"] >= best_grouped - 0.10
    ].sort_values("ordered_pr_auc_median", ascending=False)
    selected = eligible.iloc[0]
    selected_name = str(selected["model"])

    holdout_subset = {
        name: probabilities
        for name, probabilities in holdout_predictions.items()
        if name != "random_forest_no_grinding"
    }
    configure_style()
    holdout_model_curves(
        y[holdout],
        holdout_subset,
        FIGURES_DIR / "07_holdout_roc_pr_curves.png",
    )
    comparison_metric_chart(summary, FIGURES_DIR / "08_grouped_pr_auc_comparison.png")
    ordered_backtest_chart(metrics, FIGURES_DIR / "09_ordered_backtest.png")
    primary_confusion_matrix(
        y[holdout],
        holdout_predictions[selected_name],
        selected_name,
        FIGURES_DIR / "10_primary_holdout_confusion_matrix.png",
    )

    joblib.dump(fitted_models[selected_name], MODELS_DIR / "selected_model.joblib")

    selection = {
        "selected_model": selected_name,
        "selection_rule": (
            "Among interpretable/main candidates within 0.10 grouped-CV PR-AUC "
            "of the best result, select the highest median ordered-backtest "
            "PR-AUC. The final holdout was not used for model selection."
        ),
        "selected_grouped_pr_auc": float(selected["pr_auc_mean"]),
        "selected_ordered_median_pr_auc": float(
            selected["ordered_pr_auc_median"]
        ),
        "best_grouped_pr_auc": best_grouped,
        "development_records": int(len(development)),
        "holdout_records": int(len(holdout)),
        "development_positive_rate": float(y[development].mean()),
        "holdout_positive_rate": float(y[holdout].mean()),
        "features": bundle.features,
        "feature_count": len(bundle.features),
        "cf2b_feature": CF2B_FEATURE,
    }
    (SUMMARY_DIR / "model_selection.json").write_text(
        json.dumps(selection, indent=2), encoding="utf-8"
    )

    reported = summary[
        summary["validation"].isin(
            ["random_cv", "grouped_cv", "grouped_holdout"]
        )
    ]
    reported.to_csv(SUMMARY_DIR / "model_performance_key.csv", index=False)
    print("Model comparison complete.")
    print(f"Development records: {len(development):,}")
    print(f"Holdout records: {len(holdout):,}")
    print(f"Selected model by grouped CV: {selected_name}")
    print(
        reported[
            [
                "model",
                "validation",
                "pr_auc_mean",
                "roc_auc_mean",
                "f1_mean",
                "recall_mean",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()

