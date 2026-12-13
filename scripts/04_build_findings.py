from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SUMMARY_DIR = PROJECT_ROOT / "artifacts" / "summary"


def load_json(name: str) -> dict:
    return json.loads((SUMMARY_DIR / name).read_text(encoding="utf-8"))


def markdown_table(frame: pd.DataFrame) -> str:
    headers = [frame.index.name or "Model", *map(str, frame.columns)]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|---|" + "|".join("---:" for _ in frame.columns) + "|",
    ]
    for index, row in frame.iterrows():
        lines.append(
            f"| {index} | " + " | ".join(f"{value:.3f}" for value in row.values) + " |"
        )
    return "\n".join(lines)


def main() -> None:
    audit = load_json("data_audit.json")
    selection = load_json("model_selection.json")
    interpretation = load_json("interpretability_results.json")
    summary = pd.read_csv(SUMMARY_DIR / "model_metrics_summary.csv")
    all_metrics = pd.read_csv(SUMMARY_DIR / "model_metrics_all.csv")
    importance = pd.read_csv(SUMMARY_DIR / "permutation_importance.csv")
    coefficients = pd.read_csv(SUMMARY_DIR / "logistic_coefficients.csv")

    key_metrics = summary[
        summary["validation"].isin(
            ["random_cv", "grouped_cv", "grouped_holdout"]
        )
    ].copy()
    display_names = {
        "dummy_prior": "Majority baseline",
        "logit_cf2b": "CF2-B logistic",
        "logit_all": "All-feature logistic",
        "decision_tree": "Decision tree",
        "random_forest": "Random forest",
        "random_forest_no_grinding": "RF without grinding counts",
    }
    validation_names = {
        "random_cv": "Random CV",
        "grouped_cv": "Grouped CV",
        "grouped_holdout": "Grouped holdout",
    }
    key_metrics["display_model"] = key_metrics["model"].map(display_names)
    key_metrics["display_validation"] = key_metrics["validation"].map(
        validation_names
    )

    ordered = all_metrics[all_metrics["validation"].eq("ordered_backtest")].copy()
    ordered["display_model"] = ordered["model"].map(display_names)
    ordered_table = ordered.pivot_table(
        index="display_model",
        columns="test_block",
        values="pr_auc",
        aggfunc="mean",
    )
    ordered_table.columns = [f"Block {int(column) + 1}" for column in ordered_table.columns]

    dataset = audit["dataset"]
    threshold = interpretation["holdout_at_selected_threshold"]
    top_features = importance.head(8).copy()
    strongest_positive = coefficients.sort_values(
        "standardized_log_odds_coefficient", ascending=False
    ).head(5)
    strongest_negative = coefficients.sort_values(
        "standardized_log_odds_coefficient", ascending=True
    ).head(5)

    lines = [
        "# Report-Ready Analysis Findings",
        "",
        "## Research focus",
        "",
        "The study tests whether routine grinding and pressure variables predict",
        "PFA foreign-material defects and whether conclusions remain credible under",
        "grouped and ordered validation.",
        "",
        "## Data audit",
        "",
        f"- The source has {dataset['raw_shape'][0]:,} records and "
        f"{dataset['raw_shape'][1]} columns.",
        f"- The modelling table has {dataset['clean_feature_count']} non-redundant "
        f"features after removing {len(audit['removed_columns'])} constant or "
        "identical fields.",
        f"- There are no missing cells; the target positive rate is "
        f"{audit['target']['1']['rate']:.2%}.",
        f"- There are {dataset['duplicate_full_rows']} complete duplicate rows and "
        f"{dataset['duplicate_signature_groups']} duplicate feature-signature groups.",
        f"- CF2-B usage has a Spearman correlation of "
        f"{audit['cf2b_order']['spearman_row_position']:.3f} with record position.",
        "- The sample class rate is not a production defect rate.",
        "",
        "## Model evidence",
        "",
        "| Model | Validation | PR-AUC | ROC-AUC | F1 | Recall |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for _, row in key_metrics.sort_values(
        ["validation", "pr_auc_mean"], ascending=[True, False]
    ).iterrows():
        lines.append(
            f"| {row['display_model']} | {row['display_validation']} | "
            f"{row['pr_auc_mean']:.3f} | {row['roc_auc_mean']:.3f} | "
            f"{row['f1_mean']:.3f} | {row['recall_mean']:.3f} |"
        )

    lines.extend(
        [
            "",
            "The selected decision model is **"
            + display_names[selection["selected_model"]]
            + "**. "
            + selection["selection_rule"],
            "",
            "### Final grouped holdout",
            "",
            f"- PR-AUC: {interpretation['holdout_pr_auc']:.3f}",
            f"- ROC-AUC: {threshold['roc_auc']:.3f}",
            f"- Precision at the development-selected threshold "
            f"{interpretation['best_f2_threshold']:.2f}: {threshold['precision']:.3f}",
            f"- Recall: {threshold['recall']:.3f}",
            f"- F1: {threshold['f1']:.3f}",
            f"- Brier score: {threshold['brier']:.3f}",
            "",
            "The threshold was selected from grouped out-of-fold development",
            "predictions and then evaluated once on the holdout.",
            "",
            "## Ordered-stage stress test",
            "",
            markdown_table(ordered_table.round(3)),
            "",
            "The third block is a difficult transition period with a low training",
            "positive rate. Models should therefore not be presented as equally",
            "reliable across all usage stages.",
            "",
            "## Main factor associations",
            "",
            "| Rank | Feature | Mean PR-AUC decrease after permutation |",
            "|---:|---|---:|",
        ]
    )
    for rank, row in top_features.iterrows():
        lines.append(
            f"| {rank + 1} | {row['feature']} | "
            f"{row['permutation_importance_mean']:.3f} |"
        )

    lines.extend(
        [
            "",
            "Both TFT-B and CF2-B grinding-disc usage are consistently among the",
            "strongest model associations. The no-grinding ablation also loses",
            f"{selection['best_grouped_pr_auc'] - summary.loc[summary['model'].eq('random_forest_no_grinding') & summary['validation'].eq('grouped_cv'), 'pr_auc_mean'].iloc[0]:.3f} "
            "PR-AUC relative to the best grouped-CV result, showing that the",
            "grinding-history variables carry substantial predictive information.",
            "",
            "### Standardised logistic coefficients",
            "",
            "Strongest positive coefficients: "
            + ", ".join(
                f"{row.feature} ({row.standardized_log_odds_coefficient:.2f})"
                for row in strongest_positive.itertuples()
            )
            + ".",
            "",
            "Strongest negative coefficients: "
            + ", ".join(
                f"{row.feature} ({row.standardized_log_odds_coefficient:.2f})"
                for row in strongest_negative.itertuples()
            )
            + ".",
            "",
            "Several process settings are strongly correlated. Individual",
            "coefficient signs should not be read as isolated causal effects.",
            "",
            "## Engineering interpretation",
            "",
            "A maintenance warning based only on CF2-B usage is materially weaker",
            "than a model that combines TFT-B and CF2-B history with selected",
            "pressure and compensation settings. The results support a two-level",
            "monitoring rule: early risk screening from grinding usage followed by",
            "confirmation using the other process parameters.",
            "",
            "## Limitations",
            "",
            "1. The CSV has no timestamp; ordered validation is a process-progression",
            "   stress test, not proof of temporal generalisation.",
            "2. The target definition was not independently documented in the CSV.",
            "3. The sample positive rate cannot be compared directly with the",
            "   production foreign-material ratios in the enterprise presentation.",
            "4. Predictive importance is association, not causality.",
            "5. The near-perfect random-forest result suggests near-deterministic",
            "   setting combinations or regime-specific structure; it is therefore",
            "   retained as a sensitivity model rather than the primary decision model.",
            "6. The threshold is a candidate operating point and requires prospective",
            "   validation before deployment.",
            "",
        ]
    )
    (SUMMARY_DIR / "analysis_findings.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print(SUMMARY_DIR / "analysis_findings.md")


if __name__ == "__main__":
    main()

