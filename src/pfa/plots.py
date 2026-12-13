from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    precision_recall_curve,
    roc_curve,
)


BLUE = "#2F6BFF"
RED = "#E05252"
TEAL = "#159A9C"
SLATE = "#425466"
GRID = "#E7ECF2"
PALETTE = [BLUE, RED, TEAL, "#8B6ACF", "#E8A23D"]
MODEL_LABELS = {
    "dummy_prior": "Majority baseline",
    "logit_cf2b": "CF2-B logistic",
    "logit_all": "All-feature logistic",
    "decision_tree": "Decision tree",
    "random_forest": "Random forest",
    "random_forest_no_grinding": "Random forest without grinding counts",
}


def configure_style() -> None:
    sns.set_theme(style="whitegrid")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.edgecolor": SLATE,
            "axes.linewidth": 0.8,
            "grid.color": GRID,
            "grid.linewidth": 0.7,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 220,
            "savefig.bbox": "tight",
        }
    )


def save_figure(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def shorten(label: str, maximum: int = 34) -> str:
    replacements = {
        "Use times of ": "",
        "Times of using ": "",
        " grinding disc": " disc",
        " grinding disk": " disc",
    }
    short = label
    for source, target in replacements.items():
        short = short.replace(source, target)
    return short if len(short) <= maximum else short[: maximum - 1] + "…"


def target_distribution(frame: pd.DataFrame, output: Path) -> None:
    counts = frame["Y"].value_counts().sort_index()
    labels = ["No defect (0)", "Defect (1)"]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    bars = ax.bar(labels, counts.values, color=[BLUE, RED], width=0.62)
    total = counts.sum()
    for bar, count in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + total * 0.012,
            f"{count:,}\n({count / total:.1%})",
            ha="center",
            va="bottom",
            color=SLATE,
            fontsize=10,
        )
    ax.set_title("Binary target distribution")
    ax.set_ylabel("Records")
    ax.set_ylim(0, counts.max() * 1.22)
    sns.despine(ax=ax)
    save_figure(fig, output)


def cf2b_decile_risk(frame: pd.DataFrame, output: Path) -> None:
    column = "Use times of CF2-B grinding disc"
    working = frame[["Y", column]].copy()
    working["decile"] = pd.qcut(
        working[column], q=10, labels=False, duplicates="drop"
    ) + 1
    summary = (
        working.groupby("decile")
        .agg(positive_rate=("Y", "mean"), maximum=(column, "max"))
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    bars = ax.bar(
        summary["decile"],
        summary["positive_rate"],
        color=[plt.cm.Blues(0.35 + 0.055 * i) for i in range(len(summary))],
        width=0.72,
    )
    for bar, value in zip(bars, summary["positive_rate"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.012,
            f"{value:.1%}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=SLATE,
        )
    ax.set_title("Observed defect rate by CF2-B grinding-disc usage decile")
    ax.set_xlabel("Ordered usage decile")
    ax.set_ylabel("Sample positive rate")
    ax.set_xticks(summary["decile"])
    ax.set_ylim(0, min(1.0, summary["positive_rate"].max() * 1.20))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    sns.despine(ax=ax)
    save_figure(fig, output)


def correlation_heatmap(frame: pd.DataFrame, output: Path) -> None:
    features = [column for column in frame.columns if column != "Y"]
    correlations = frame[features + ["Y"]].corr(method="pearson")
    labels = [shorten(column, 28) for column in correlations.columns]
    fig, ax = plt.subplots(figsize=(12.5, 10.5))
    mask = np.triu(np.ones_like(correlations, dtype=bool), k=1)
    sns.heatmap(
        correlations,
        mask=mask,
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.35,
        linecolor="white",
        cbar_kws={"shrink": 0.72, "label": "Pearson correlation"},
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_title("Correlation structure after removing redundant variables")
    plt.setp(ax.get_xticklabels(), rotation=70, ha="right", fontsize=7.5)
    plt.setp(ax.get_yticklabels(), rotation=0, fontsize=7.5)
    save_figure(fig, output)


def target_correlations(frame: pd.DataFrame, output: Path) -> pd.Series:
    features = [column for column in frame.columns if column != "Y"]
    correlations = (
        frame[features + ["Y"]]
        .corr(method="pearson")["Y"]
        .drop("Y")
        .sort_values(key=np.abs, ascending=False)
    )
    top = correlations.head(12).sort_values()
    fig, ax = plt.subplots(figsize=(8.8, 5.8))
    colors = [RED if value > 0 else BLUE for value in top.values]
    ax.barh([shorten(label, 38) for label in top.index], top.values, color=colors)
    for index, value in enumerate(top.values):
        ax.text(
            value + (0.008 if value >= 0 else -0.008),
            index,
            f"{value:.3f}",
            va="center",
            ha="left" if value >= 0 else "right",
            fontsize=8.5,
            color=SLATE,
        )
    ax.axvline(0, color=SLATE, linewidth=0.9)
    ax.set_title("Strongest Pearson correlations with the defect target")
    ax.set_xlabel("Correlation with Y")
    sns.despine(ax=ax)
    save_figure(fig, output)
    return correlations


def feature_distribution_grid(frame: pd.DataFrame, features: list[str], output: Path) -> None:
    selected = features[:8]
    fig, axes = plt.subplots(4, 2, figsize=(12.2, 12.0))
    for ax, column in zip(axes.flat, selected):
        sns.boxplot(
            data=frame,
            x="Y",
            y=column,
            hue="Y",
            palette={0: BLUE, 1: RED},
            legend=False,
            width=0.55,
            fliersize=2.5,
            ax=ax,
        )
        ax.set_title(shorten(column, 42), fontsize=11)
        ax.set_xlabel("Defect class")
        ax.set_ylabel("")
        ax.set_xticks([0, 1], ["0", "1"])
        sns.despine(ax=ax)
    for ax in axes.flat[len(selected) :]:
        ax.axis("off")
    fig.suptitle(
        "Distributions of the strongest features by defect class",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout()
    save_figure(fig, output)


def ordered_risk(frame: pd.DataFrame, output: Path) -> None:
    working = frame[["Y"]].copy()
    working["record_position"] = np.arange(1, len(working) + 1)
    working["rolling_rate"] = working["Y"].rolling(100, min_periods=20).mean()
    fig, ax = plt.subplots(figsize=(9.2, 4.5))
    ax.scatter(
        working["record_position"],
        working["Y"],
        s=6,
        alpha=0.12,
        color=SLATE,
        label="Individual record",
    )
    ax.plot(
        working["record_position"],
        working["rolling_rate"],
        color=RED,
        linewidth=2.2,
        label="100-record rolling positive rate",
    )
    ax.set_ylim(-0.03, 1.03)
    ax.set_title("Defect rate changes across the supplied record order")
    ax.set_xlabel("Record position in CSV")
    ax.set_ylabel("Defect indicator / rolling rate")
    ax.legend(frameon=False, loc="upper left")
    sns.despine(ax=ax)
    save_figure(fig, output)


def holdout_model_curves(
    targets: np.ndarray, predictions: dict[str, np.ndarray], output: Path
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6))
    for index, (name, probabilities) in enumerate(predictions.items()):
        color = PALETTE[index % len(PALETTE)]
        fpr, tpr, _ = roc_curve(targets, probabilities)
        precision, recall, _ = precision_recall_curve(targets, probabilities)
        ap = average_precision_score(targets, probabilities)
        display_name = MODEL_LABELS.get(name, name)
        axes[0].plot(
            fpr,
            tpr,
            color=color,
            linewidth=2,
            label=f"{display_name} (AP={ap:.3f})",
        )
        axes[1].plot(
            recall, precision, color=color, linewidth=2, label=display_name
        )
    axes[0].plot([0, 1], [0, 1], color=SLATE, linestyle="--", linewidth=1)
    axes[0].set_title("Holdout ROC curves")
    axes[0].set_xlabel("False-positive rate")
    axes[0].set_ylabel("True-positive rate")
    axes[1].set_title("Holdout precision-recall curves")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].axhline(
        targets.mean(), color=SLATE, linestyle="--", linewidth=1, label="Prevalence"
    )
    for ax in axes:
        ax.legend(frameon=False, fontsize=8)
        sns.despine(ax=ax)
    fig.tight_layout()
    save_figure(fig, output)


def comparison_metric_chart(summary: pd.DataFrame, output: Path) -> None:
    ordered = (
        summary[summary["validation"] == "grouped_cv"]
        .sort_values("pr_auc_mean", ascending=True)
        .copy()
    )
    ordered["display_name"] = ordered["model"].map(MODEL_LABELS).fillna(
        ordered["model"]
    )
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    bars = ax.barh(ordered["display_name"], ordered["pr_auc_mean"], color=BLUE)
    for bar, value in zip(bars, ordered["pr_auc_mean"]):
        ax.text(
            value + 0.008,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.3f}",
            va="center",
            fontsize=9,
            color=SLATE,
        )
    ax.axvline(
        ordered["prevalence"].iloc[0],
        color=RED,
        linestyle="--",
        label="Positive prevalence",
    )
    ax.set_title("Grouped cross-validation performance")
    ax.set_xlabel("Mean PR-AUC")
    ax.set_xlim(0, 1.02)
    ax.legend(frameon=False, loc="lower right")
    sns.despine(ax=ax)
    save_figure(fig, output)


def ordered_backtest_chart(frame: pd.DataFrame, output: Path) -> None:
    models = [
        "logit_cf2b",
        "logit_all",
        "decision_tree",
        "random_forest",
        "random_forest_no_grinding",
    ]
    working = frame[
        frame["model"].isin(models)
        & frame["validation"].eq("ordered_backtest")
    ]
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    for index, (name, subgroup) in enumerate(working.groupby("model", sort=False)):
        subgroup = subgroup.groupby("test_block", as_index=False)["pr_auc"].mean()
        ax.plot(
            subgroup["test_block"] + 1,
            subgroup["pr_auc"],
            marker="o",
            linewidth=2,
            color=PALETTE[index % len(PALETTE)],
            label=MODEL_LABELS.get(name, name),
        )
    ax.set_title("Ordered-stage backtest: performance on later usage blocks")
    ax.set_xlabel("Test block (increasing record order)")
    ax.set_ylabel("PR-AUC")
    ax.set_ylim(0, 1.02)
    ax.set_xticks(sorted(working["test_block"].unique() + 1))
    ax.legend(frameon=False, fontsize=8)
    sns.despine(ax=ax)
    save_figure(fig, output)


def primary_confusion_matrix(
    targets: np.ndarray, probabilities: np.ndarray, model_name: str, output: Path
) -> None:
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ConfusionMatrixDisplay.from_predictions(
        targets,
        (probabilities >= 0.5).astype(int),
        labels=[0, 1],
        display_labels=["No defect", "Defect"],
        cmap="Blues",
        colorbar=False,
        ax=ax,
    )
    ax.set_title(
        f"Holdout confusion matrix: {MODEL_LABELS.get(model_name, model_name)}"
    )
    save_figure(fig, output)


