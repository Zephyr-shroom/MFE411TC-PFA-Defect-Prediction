# PFA Foreign-Material Defect Prediction

**Course:** MFE411TC — Big Data Analysis for Manufacturing  
**Case:** Case 2 — Production Cut / PFA foreign-material defects  
**Author:** Nianxi Wu  
**Status:** Analysis complete; report under review  
**Last updated:** 13 December 2026

## Project summary

This repository contains the Python implementation for an interpretable
machine-learning study of PFA foreign-material defects. The task predicts the
binary target `Y` and identifies process variables associated with defect risk.

The study has two validation views:

- **Grouped validation** keeps identical process signatures in the same fold to
  prevent duplicate-record leakage.
- **Ordered-stage backtesting** trains on earlier records and tests on later
  grinding-disc usage blocks.

The main metric is PR-AUC because positive records represent 26.70% of the
dataset. Precision, recall, F1, ROC-AUC, Brier score, permutation importance,
and SHAP are also reported.

## Main results

| Model | Grouped PR-AUC | Holdout PR-AUC |
|---|---:|---:|
| Majority baseline | 0.267 | 0.268 |
| CF2-B usage only (logistic) | 0.641 | 0.692 |
| All-feature logistic | 0.921 | 0.911 |
| Decision tree | 0.964 | 0.962 |
| Random forest | 0.999 | 1.000 |
| Random forest without grinding counts | 0.889 | 0.908 |

The all-feature logistic model was selected as the more interpretable decision
model. TFT-B and CF2-B grinding-disc usage were consistently important, but
ordered-stage performance was not stable across every process phase.

## Data and confidentiality

The source CSV is confidential and is not included in this repository. Place
the authorized file locally and pass its path with `--data`, or set
`PFA_DATA_PATH`.

Do not commit:

- the source CSV or enterprise scenario documents;
- record-level predictions or train/test assignments;
- fitted model binaries;
- credentials, access tokens, or private absolute paths.

The public/uploadable repository contains source code, configuration, tests,
aggregated metrics, and non-record-level figures.

## Quick start

Python 3.10 or newer is required; Python 3.12 is recommended.

```powershell
python -m pip install -r requirements.txt
$env:PYTHONPATH="$PWD\src"
python scripts/run_all.py --data "C:\path\to\Cut.csv"
```

The runner performs data auditing, model comparison, interpretation, and
summary generation. It fails immediately if any stage fails.

Run individual stages if needed:

```powershell
python scripts/01_data_audit.py --data "C:\path\to\Cut.csv"
python scripts/02_modeling.py --data "C:\path\to\Cut.csv"
python scripts/03_interpretability.py --data "C:\path\to\Cut.csv"
python scripts/04_build_findings.py
```

## Repository layout

```text
.
├── src/pfa/                  # Reusable analysis package
├── scripts/                  # Pipeline entry points and report builder
├── tests/                    # Unit and data-dependent checks
├── artifacts/summary/        # Aggregated result tables and summaries
├── artifacts/figures/        # Report figures
├── data/README.md            # Local data placement instructions
├── .github/workflows/        # GitHub Actions test workflow
├── pyproject.toml            # Package metadata
└── requirements.txt          # Runtime dependencies
```

## Testing

The lightweight metric tests run without the confidential dataset. Data and
model integration tests are skipped automatically when the CSV is unavailable.

```powershell
$env:PYTHONPATH="$PWD\src"
python scripts/check_repository.py
python -m unittest discover -s tests -v
```

## Reproducibility notes

- Group identifiers are generated from the complete cleaned feature vector.
- Random seeds are fixed in the configuration.
- The independent holdout is not used for model or threshold selection.
- Required thresholds are selected from grouped out-of-fold development data.
- The report builder accepts explicit `--template` and `--output` paths.

## Report

The Word report is maintained separately from this code package.