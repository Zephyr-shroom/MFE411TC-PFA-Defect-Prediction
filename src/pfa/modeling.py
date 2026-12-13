from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedGroupKFold,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from pfa.config import (
    CF2B_FEATURE,
    GRINDING_FEATURES,
    RANDOM_SEED,
    TARGET,
)
from pfa.data import DatasetBundle


@dataclass(frozen=True)
class ModelSpec:
    name: str
    estimator: Any
    features: list[str]
    category: str


def build_model_specs(bundle: DatasetBundle) -> list[ModelSpec]:
    """Return a deliberately compact model ladder for fair comparison."""

    all_features = bundle.features
    no_grinding = [
        feature for feature in all_features if feature not in GRINDING_FEATURES
    ]
    return [
        ModelSpec(
            name="dummy_prior",
            estimator=DummyClassifier(strategy="prior"),
            features=all_features,
            category="baseline",
        ),
        ModelSpec(
            name="logit_cf2b",
            estimator=Pipeline(
                [
                    ("scale", StandardScaler()),
                    (
                        "model",
                        LogisticRegression(
                            class_weight="balanced",
                            max_iter=5000,
                            random_state=RANDOM_SEED,
                        ),
                    ),
                ]
            ),
            features=[CF2B_FEATURE],
            category="single_feature_baseline",
        ),
        ModelSpec(
            name="logit_all",
            estimator=Pipeline(
                [
                    ("scale", StandardScaler()),
                    (
                        "model",
                        LogisticRegression(
                            class_weight="balanced",
                            max_iter=5000,
                            random_state=RANDOM_SEED,
                        ),
                    ),
                ]
            ),
            features=all_features,
            category="interpretable",
        ),
        ModelSpec(
            name="decision_tree",
            estimator=DecisionTreeClassifier(
                max_depth=4,
                min_samples_leaf=25,
                class_weight="balanced",
                random_state=RANDOM_SEED,
            ),
            features=all_features,
            category="interpretable",
        ),
        ModelSpec(
            name="random_forest",
            estimator=RandomForestClassifier(
                n_estimators=600,
                max_features="sqrt",
                min_samples_leaf=5,
                class_weight="balanced_subsample",
                random_state=RANDOM_SEED,
                n_jobs=-1,
            ),
            features=all_features,
            category="main_model",
        ),
        ModelSpec(
            name="random_forest_no_grinding",
            estimator=RandomForestClassifier(
                n_estimators=600,
                max_features="sqrt",
                min_samples_leaf=5,
                class_weight="balanced_subsample",
                random_state=RANDOM_SEED,
                n_jobs=-1,
            ),
            features=no_grinding,
            category="ablation",
        ),
    ]


def prediction_metrics(
    targets: np.ndarray, probabilities: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    predictions = (probabilities >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(targets, predictions)),
        "precision": float(
            precision_score(targets, predictions, zero_division=0)
        ),
        "recall": float(recall_score(targets, predictions, zero_division=0)),
        "f1": float(f1_score(targets, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(targets, probabilities)),
        "pr_auc": float(average_precision_score(targets, probabilities)),
        "brier": float(brier_score_loss(targets, probabilities)),
        "predicted_positive_rate": float(predictions.mean()),
    }


def grouped_holdout_indices(
    frame: pd.DataFrame, groups: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Use one grouped and stratified fold as the final holdout."""

    splitter = StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=RANDOM_SEED
    )
    development, holdout = next(splitter.split(frame, frame[TARGET], groups))
    return development, holdout


def run_cross_validation(
    spec: ModelSpec,
    frame: pd.DataFrame,
    groups: np.ndarray | None,
    splitter: Any,
    validation_name: str,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    fold_rows = []
    prediction_rows = []
    x = frame[spec.features]
    y = frame[TARGET].to_numpy()
    split_args = (x, y) if groups is None else (x, y, groups)
    for fold, (train_index, test_index) in enumerate(splitter.split(*split_args), start=1):
        model = clone(spec.estimator)
        model.fit(x.iloc[train_index], y[train_index])
        probabilities = model.predict_proba(x.iloc[test_index])[:, 1]
        row = {
            "model": spec.name,
            "category": spec.category,
            "validation": validation_name,
            "fold": fold,
            "train_records": len(train_index),
            "test_records": len(test_index),
            "test_positive_rate": float(y[test_index].mean()),
            **prediction_metrics(y[test_index], probabilities),
        }
        fold_rows.append(row)
        for record_index, target, probability in zip(
            test_index, y[test_index], probabilities
        ):
            prediction_rows.append(
                {
                    "record_index": int(record_index),
                    "model": spec.name,
                    "validation": validation_name,
                    "fold": fold,
                    "target": int(target),
                    "probability": float(probability),
                }
            )
    return pd.DataFrame(fold_rows), prediction_rows


def fit_holdout_models(
    specs: list[ModelSpec],
    frame: pd.DataFrame,
    development: np.ndarray,
    holdout: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, Any]]:
    rows = []
    predictions: dict[str, np.ndarray] = {}
    fitted: dict[str, Any] = {}
    x = frame
    y = frame[TARGET].to_numpy()
    for spec in specs:
        model = clone(spec.estimator)
        model.fit(x.iloc[development][spec.features], y[development])
        probabilities = model.predict_proba(x.iloc[holdout][spec.features])[:, 1]
        predictions[spec.name] = probabilities
        fitted[spec.name] = model
        rows.append(
            {
                "model": spec.name,
                "category": spec.category,
                "validation": "grouped_holdout",
                "train_records": len(development),
                "test_records": len(holdout),
                "test_positive_rate": float(y[holdout].mean()),
                **prediction_metrics(y[holdout], probabilities),
            }
        )
    return pd.DataFrame(rows), predictions, fitted


def run_ordered_backtests(
    specs: list[ModelSpec],
    frame: pd.DataFrame,
    ordered_blocks: np.ndarray,
) -> pd.DataFrame:
    rows = []
    y = frame[TARGET].to_numpy()
    x = frame
    for test_block in range(2, int(ordered_blocks.max()) + 1):
        development = np.flatnonzero(ordered_blocks < test_block)
        holdout = np.flatnonzero(ordered_blocks == test_block)
        if y[development].min() == y[development].max():
            continue
        for spec in specs:
            model = clone(spec.estimator)
            model.fit(x.iloc[development][spec.features], y[development])
            probabilities = model.predict_proba(x.iloc[holdout][spec.features])[:, 1]
            rows.append(
                {
                    "model": spec.name,
                    "category": spec.category,
                    "validation": "ordered_backtest",
                    "test_block": int(test_block),
                    "train_records": len(development),
                    "test_records": len(holdout),
                    "train_positive_rate": float(y[development].mean()),
                    "test_positive_rate": float(y[holdout].mean()),
                    "train_maximum_cf2b_usage": float(
                        frame.iloc[development][CF2B_FEATURE].max()
                    ),
                    "test_minimum_cf2b_usage": float(
                        frame.iloc[holdout][CF2B_FEATURE].min()
                    ),
                    **prediction_metrics(y[holdout], probabilities),
                }
            )
    return pd.DataFrame(rows)


def summarize_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    numeric = [
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
        "brier",
        "predicted_positive_rate",
    ]
    rows = []
    for (model, category, validation), group in metrics.groupby(
        ["model", "category", "validation"], sort=False
    ):
        row = {
            "model": model,
            "category": category,
            "validation": validation,
            "folds": int(group["fold"].nunique())
            if "fold" in group
            else len(group),
            "prevalence": float(
                group["test_positive_rate"].mean()
                if "test_positive_rate" in group
                else np.nan
            ),
        }
        for column in numeric:
            row[f"{column}_mean"] = float(group[column].mean())
            row[f"{column}_std"] = float(group[column].std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)

