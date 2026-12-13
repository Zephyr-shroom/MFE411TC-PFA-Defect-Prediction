from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from pfa.config import (
    CF2B_FEATURE,
    CONSTANT_COLUMNS,
    GRINDING_FEATURES,
    ORDERED_BLOCKS,
    REDUNDANT_COLUMNS,
    TARGET,
)


@dataclass(frozen=True)
class DatasetBundle:
    """Raw data plus cleaned features and validation metadata."""

    raw: pd.DataFrame
    clean: pd.DataFrame
    features: list[str]
    group_ids: np.ndarray
    ordered_blocks: np.ndarray


def load_data(path: str | Path) -> pd.DataFrame:
    """Load and validate the confidential source CSV."""

    data_path = Path(path)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Source CSV not found: {data_path}. Pass --data or set PFA_DATA_PATH."
        )
    frame = pd.read_csv(data_path)
    required = {TARGET, CF2B_FEATURE, *GRINDING_FEATURES, *REDUNDANT_COLUMNS}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Source CSV is missing required columns: {missing}")
    if frame.empty:
        raise ValueError("Source CSV contains no records.")
    if not set(frame[TARGET].dropna().unique()).issubset({0, 1}):
        raise ValueError("The target Y must be binary with values 0 and 1.")
    return frame


def _assert_columns_are_redundant(frame: pd.DataFrame) -> None:
    pairs = [
        ("TFT grinding speed", "CF2 Grinding speed"),
        ("Downwind knife 1 pressure", "Up Feeding knife pressure"),
        ("Downwind knife 4 pressure", "Down water knife 2 Pressure"),
    ]
    for kept, removed in pairs:
        if not frame[kept].equals(frame[removed]):
            raise ValueError(f"Expected duplicate columns differ: {kept}, {removed}")
    for column in CONSTANT_COLUMNS:
        if frame[column].nunique(dropna=False) != 1:
            raise ValueError(f"Expected constant column varies: {column}")


def _assign_ordered_blocks(frame: pd.DataFrame, group_ids: np.ndarray) -> np.ndarray:
    """Assign whole feature groups to ordered blocks using their first row."""

    row_block = pd.qcut(
        np.arange(len(frame)), q=ORDERED_BLOCKS, labels=False, duplicates="drop"
    )
    group_block = (
        pd.DataFrame({"group_id": group_ids, "row_block": row_block})
        .groupby("group_id", sort=False)["row_block"]
        .min()
    )
    return group_block.loc[group_ids].to_numpy()


def prepare_dataset(path: str | Path) -> DatasetBundle:
    """Remove redundant fields and create stable validation identifiers."""

    raw = load_data(path)
    _assert_columns_are_redundant(raw)

    dropped = set(CONSTANT_COLUMNS + REDUNDANT_COLUMNS)
    clean = raw.drop(columns=sorted(dropped)).copy()
    if clean.isna().any().any():
        raise ValueError("Cleaned modelling data contain missing values.")

    features = [column for column in clean.columns if column != TARGET]
    signature = clean[features].astype(str).agg("|".join, axis=1)
    group_ids, _ = pd.factorize(signature, sort=False)
    ordered_blocks = _assign_ordered_blocks(clean, group_ids)

    return DatasetBundle(
        raw=raw,
        clean=clean,
        features=features,
        group_ids=group_ids,
        ordered_blocks=ordered_blocks,
    )

