from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pfa.config import CF2B_FEATURE, GRINDING_FEATURES, TARGET
from pfa.data import DatasetBundle


def _column_digest(series: pd.Series) -> str:
    values = series.astype(str).str.cat(sep="\0").encode("utf-8")
    return hashlib.sha256(values).hexdigest()


def find_identical_columns(frame: pd.DataFrame, features: list[str]) -> list[list[str]]:
    digest_groups: dict[str, list[str]] = {}
    for column in features:
        digest_groups.setdefault(_column_digest(frame[column]), []).append(column)
    return [group for group in digest_groups.values() if len(group) > 1]


def feature_effect_sizes(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    rows = []
    for column in features:
        group_0 = frame.loc[frame[TARGET] == 0, column].astype(float)
        group_1 = frame.loc[frame[TARGET] == 1, column].astype(float)
        pooled = np.sqrt((group_0.var(ddof=1) + group_1.var(ddof=1)) / 2)
        effect = (group_1.mean() - group_0.mean()) / pooled if pooled > 0 else 0.0
        rows.append(
            {
                "feature": column,
                "mean_class_0": group_0.mean(),
                "mean_class_1": group_1.mean(),
                "standardized_mean_difference": effect,
                "abs_effect": abs(effect),
            }
        )
    return pd.DataFrame(rows).sort_values("abs_effect", ascending=False)


def build_audit(bundle: DatasetBundle) -> dict[str, Any]:
    raw = bundle.raw
    clean = bundle.clean
    raw_features = [column for column in bundle.features if column in raw.columns]
    signature = raw[raw_features].astype(str).agg("|".join, axis=1)
    class_counts = raw[TARGET].value_counts().sort_index()
    target_summary = {
        str(int(label)): {
            "count": int(count),
            "rate": float(count / len(raw)),
        }
        for label, count in class_counts.items()
    }

    cf2b_deciles = (
        raw.assign(
            decile=pd.qcut(raw[CF2B_FEATURE], q=10, labels=False, duplicates="drop")
            + 1
        )
        .groupby("decile")
        .agg(
            minimum=(CF2B_FEATURE, "min"),
            maximum=(CF2B_FEATURE, "max"),
            records=(TARGET, "size"),
            positive=(TARGET, "sum"),
            positive_rate=(TARGET, "mean"),
        )
        .reset_index()
    )

    threshold_rows = []
    for threshold in (50000, 53761, 60000):
        below = raw[CF2B_FEATURE] < threshold
        threshold_rows.append(
            {
                "threshold": threshold,
                "below_records": int(below.sum()),
                "below_positive_rate": float(raw.loc[below, TARGET].mean()),
                "at_or_above_records": int((~below).sum()),
                "at_or_above_positive_rate": float(raw.loc[~below, TARGET].mean()),
            }
        )

    block_summary = (
        pd.DataFrame(
            {
                "block": bundle.ordered_blocks,
                TARGET: clean[TARGET],
                CF2B_FEATURE: clean[CF2B_FEATURE],
            }
        )
        .groupby("block")
        .agg(
            records=(TARGET, "size"),
            positive=(TARGET, "sum"),
            positive_rate=(TARGET, "mean"),
            minimum_usage=(CF2B_FEATURE, "min"),
            maximum_usage=(CF2B_FEATURE, "max"),
        )
        .reset_index()
    )

    duplicate_groups = (
        pd.DataFrame({"group_id": bundle.group_ids, TARGET: clean[TARGET]})
        .groupby("group_id")
        .agg(records=(TARGET, "size"), target_unique=(TARGET, "nunique"))
    )
    duplicate_sizes = duplicate_groups["records"]

    numeric_correlations = (
        clean[bundle.features + [TARGET]]
        .corr(method="pearson")[TARGET]
        .drop(TARGET)
        .sort_values(key=np.abs, ascending=False)
    )
    return {
        "dataset": {
            "raw_shape": list(raw.shape),
            "clean_shape": list(clean.shape),
            "raw_feature_count": len(raw.columns) - 1,
            "clean_feature_count": len(bundle.features),
            "missing_cells": int(raw.isna().sum().sum()),
            "duplicate_full_rows": int(raw.duplicated().sum()),
            "feature_signature_duplicate_rows": int(signature.duplicated(keep=False).sum()),
            "unique_feature_signatures": int(signature.nunique()),
            "duplicate_signature_groups": int((duplicate_sizes > 1).sum()),
            "largest_signature_group": int(duplicate_sizes.max()),
            "conflicting_target_groups": int((duplicate_groups["target_unique"] > 1).sum()),
        },
        "target": target_summary,
        "constant_columns": [
            column for column in raw.columns if raw[column].nunique(dropna=False) == 1
        ],
        "identical_columns_in_raw": find_identical_columns(
            raw, [column for column in raw.columns if column != TARGET]
        ),
        "removed_columns": [
            column for column in raw.columns if column not in clean.columns
        ],
        "cf2b_order": {
            "pearson_row_position": float(
                pd.Series(np.arange(len(raw))).corr(raw[CF2B_FEATURE])
            ),
            "spearman_row_position": float(
                pd.Series(np.arange(len(raw))).corr(
                    raw[CF2B_FEATURE], method="spearman"
                )
            ),
            "strictly_non_decreasing": bool((raw[CF2B_FEATURE].diff().dropna() >= 0).all()),
            "pearson_with_target": float(raw[CF2B_FEATURE].corr(raw[TARGET])),
        },
        "cf2b_deciles": cf2b_deciles.to_dict(orient="records"),
        "thresholds": threshold_rows,
        "ordered_blocks": block_summary.to_dict(orient="records"),
        "top_target_correlations": [
            {"feature": str(name), "correlation": float(value)}
            for name, value in numeric_correlations.head(15).items()
        ],
        "grinding_feature_correlations": {
            feature: float(clean[feature].corr(clean[TARGET]))
            for feature in GRINDING_FEATURES
        },
    }


def write_audit_markdown(audit: dict[str, Any], output: Path) -> None:
    dataset = audit["dataset"]
    lines = [
        "# Data Audit",
        "",
        "## Dataset profile",
        "",
        f"- Raw shape: {dataset['raw_shape'][0]:,} records x {dataset['raw_shape'][1]} columns.",
        f"- Analysis shape after removing constant and identical columns: "
        f"{dataset['clean_shape'][0]:,} records x {dataset['clean_shape'][1]} columns.",
        f"- Missing cells: {dataset['missing_cells']}.",
        f"- Full duplicate rows: {dataset['duplicate_full_rows']}.",
        f"- Rows in duplicate feature groups: "
        f"{dataset['feature_signature_duplicate_rows']}.",
        f"- Duplicate feature groups: {dataset['duplicate_signature_groups']}.",
        f"- Groups with conflicting Y values: {dataset['conflicting_target_groups']}.",
        "",
        "## Target",
        "",
        "| Y | Records | Sample rate |",
        "|---:|---:|---:|",
    ]
    for label, summary in audit["target"].items():
        lines.append(
            f"| {label} | {summary['count']:,} | {summary['rate']:.2%} |"
        )
    lines.extend(
        [
            "",
            "The sample positive rate is not a production defect-rate estimate.",
            "",
            "## Removed variables",
            "",
        ]
    )
    lines.extend(f"- `{column}`" for column in audit["removed_columns"])
    lines.extend(
        [
            "",
            "## Ordered process progression",
            "",
            f"- Pearson correlation between CSV row position and CF2-B usage: "
            f"{audit['cf2b_order']['pearson_row_position']:.4f}.",
            f"- Spearman correlation: "
            f"{audit['cf2b_order']['spearman_row_position']:.4f}.",
            f"- Strictly non-decreasing: {audit['cf2b_order']['strictly_non_decreasing']}.",
            "",
            "The CSV has no timestamp. Ordered blocks are therefore a stress test",
            "across the observed process progression, not proof of temporal order.",
            "",
            "## CF2-B usage thresholds",
            "",
            "| Threshold | Below: n | Below: Y=1 | At/above: n | At/above: Y=1 |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for row in audit["thresholds"]:
        lines.append(
            f"| {row['threshold']:,} | {row['below_records']:,} | "
            f"{row['below_positive_rate']:.2%} | {row['at_or_above_records']:,} | "
            f"{row['at_or_above_positive_rate']:.2%} |"
        )
    lines.extend(
        [
            "",
            "## Validation blocks",
            "",
            "| Block | Records | Y=1 rate | CF2-B range |",
            "|---:|---:|---:|---:|",
        ]
    )
    for row in audit["ordered_blocks"]:
        lines.append(
            f"| {int(row['block']) + 1} | {int(row['records']):,} | "
            f"{row['positive_rate']:.2%} | "
            f"{row['minimum_usage']:,.0f}-{row['maximum_usage']:,.0f} |"
        )
    lines.extend(
        [
            "",
            "## Modelling implications",
            "",
            "1. Remove the constant and three duplicate columns before modelling.",
            "2. Keep identical feature vectors in the same cross-validation group.",
            "3. Report grouped cross-validation and ordered backtesting separately.",
            "4. Do not interpret feature importance as causal effects.",
            "5. Use PR-AUC and class-specific metrics rather than accuracy alone.",
            "",
        ]
    )
    output.write_text("\n".join(lines), encoding="utf-8")

