from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = PROJECT_ROOT.parent

TARGET = "Y"
CF2B_FEATURE = "Use times of CF2-B grinding disc"

GRINDING_FEATURES = [
    "Times of using TFT-A grinding disk",
    "Times of using TFT-B grinding disk",
    "Use times of CF2-A grinding disc",
    "Use times of CF2-B grinding disc",
]

CONSTANT_COLUMNS = [
    "TFT grinding times",
]

REDUNDANT_COLUMNS = [
    # Kept: TFT grinding speed
    "CF2 Grinding speed",
    # Kept: Downwind knife 1 pressure
    "Up Feeding knife pressure",
    # Kept: Downwind knife 4 pressure
    "Down water knife 2 Pressure",
]

DEFAULT_DATA_PATH = Path(
    os.environ.get(
        "PFA_DATA_PATH",
        WORKSPACE_ROOT
        / "Case_2_Production_Cut"
        / "Case_2_Production_Cut"
        / "Cut.csv",
    )
)

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
SUMMARY_DIR = ARTIFACTS_DIR / "summary"
PROCESSED_DIR = ARTIFACTS_DIR / "processed"
MODELS_DIR = ARTIFACTS_DIR / "models"

RANDOM_SEED = 411
GROUP_FOLDS = 5
ORDERED_BLOCKS = 5

