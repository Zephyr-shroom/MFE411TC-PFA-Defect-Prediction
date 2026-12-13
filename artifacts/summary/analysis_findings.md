# Report-Ready Analysis Findings

## Research focus

The study tests whether routine grinding and pressure variables predict
PFA foreign-material defects and whether conclusions remain credible under
grouped and ordered validation.

## Data audit

- The source has 2,798 records and 24 columns.
- The modelling table has 19 non-redundant features after removing 4 constant or identical fields.
- There are no missing cells; the target positive rate is 26.70%.
- There are 242 complete duplicate rows and 234 duplicate feature-signature groups.
- CF2-B usage has a Spearman correlation of 1.000 with record position.
- The sample class rate is not a production defect rate.

## Model evidence

| Model | Validation | PR-AUC | ROC-AUC | F1 | Recall |
|---|---|---:|---:|---:|---:|
| Random forest | Grouped CV | 0.999 | 1.000 | 0.986 | 0.980 |
| Decision tree | Grouped CV | 0.964 | 0.989 | 0.899 | 0.973 |
| All-feature logistic | Grouped CV | 0.921 | 0.960 | 0.913 | 0.936 |
| RF without grinding counts | Grouped CV | 0.889 | 0.953 | 0.809 | 0.913 |
| CF2-B logistic | Grouped CV | 0.641 | 0.854 | 0.645 | 0.707 |
| Majority baseline | Grouped CV | 0.267 | 0.500 | 0.000 | 0.000 |
| Random forest | Grouped holdout | 1.000 | 1.000 | 0.993 | 0.987 |
| Decision tree | Grouped holdout | 0.962 | 0.990 | 0.920 | 0.993 |
| All-feature logistic | Grouped holdout | 0.911 | 0.953 | 0.910 | 0.913 |
| RF without grinding counts | Grouped holdout | 0.908 | 0.961 | 0.812 | 0.880 |
| CF2-B logistic | Grouped holdout | 0.692 | 0.861 | 0.652 | 0.707 |
| Majority baseline | Grouped holdout | 0.268 | 0.500 | 0.000 | 0.000 |
| Random forest | Random CV | 1.000 | 1.000 | 0.988 | 0.980 |
| Decision tree | Random CV | 0.965 | 0.990 | 0.899 | 0.985 |
| All-feature logistic | Random CV | 0.927 | 0.964 | 0.917 | 0.941 |
| RF without grinding counts | Random CV | 0.899 | 0.958 | 0.806 | 0.901 |
| CF2-B logistic | Random CV | 0.640 | 0.854 | 0.646 | 0.707 |
| Majority baseline | Random CV | 0.267 | 0.500 | 0.000 | 0.000 |

The selected decision model is **All-feature logistic**. Among interpretable/main candidates within 0.10 grouped-CV PR-AUC of the best result, select the highest median ordered-backtest PR-AUC. The final holdout was not used for model selection.

### Final grouped holdout

- PR-AUC: 0.911
- ROC-AUC: 0.953
- Precision at the development-selected threshold 0.45: 0.907
- Recall: 0.913
- F1: 0.910
- Brier score: 0.052

The threshold was selected from grouped out-of-fold development
predictions and then evaluated once on the holdout.

## Ordered-stage stress test

| display_model | Block 3 | Block 4 | Block 5 |
|---|---:|---:|---:|
| All-feature logistic | 0.102 | 0.991 | 0.909 |
| CF2-B logistic | 0.160 | 0.401 | 0.734 |
| Decision tree | 0.154 | 0.498 | 0.729 |
| Majority baseline | 0.150 | 0.425 | 0.684 |
| RF without grinding counts | 0.262 | 0.856 | 0.794 |
| Random forest | 0.204 | 0.981 | 0.817 |

The third block is a difficult transition period with a low training
positive rate. Models should therefore not be presented as equally
reliable across all usage stages.

## Main factor associations

| Rank | Feature | Mean PR-AUC decrease after permutation |
|---:|---|---:|
| 1 | Times of using TFT-B grinding disk | 0.509 |
| 2 | Use times of CF2-B grinding disc | 0.339 |
| 3 | Down Feeding knife pressure | 0.250 |
| 4 | CF2 grinding length compensation value | 0.182 |
| 5 | Downwind knife 1 pressure | 0.171 |
| 6 | TFT grinding pressure | 0.112 |
| 7 | Times of using TFT-A grinding disk | 0.082 |
| 8 | CF2 grinding press-in volume | 0.058 |

Both TFT-B and CF2-B grinding-disc usage are consistently among the
strongest model associations. The no-grinding ablation also loses
0.110 PR-AUC relative to the best grouped-CV result, showing that the
grinding-history variables carry substantial predictive information.

### Standardised logistic coefficients

Strongest positive coefficients: Times of using TFT-B grinding disk (3.32), Down Feeding knife pressure (2.47), Use times of CF2-B grinding disc (2.25), TFT grinding pressure (1.40), CF2 grinding pressure (0.71).

Strongest negative coefficients: CF2 grinding length compensation value (-2.86), Downwind knife 1 pressure (-2.42), Times of using TFT-A grinding disk (-1.44), CF2 grinding press-in volume (-1.20), Wind blade 4 pressure (-0.26).

Several process settings are strongly correlated. Individual
coefficient signs should not be read as isolated causal effects.

## Engineering interpretation

A maintenance warning based only on CF2-B usage is materially weaker
than a model that combines TFT-B and CF2-B history with selected
pressure and compensation settings. The results support a two-level
monitoring rule: early risk screening from grinding usage followed by
confirmation using the other process parameters.

## Limitations

1. The CSV has no timestamp; ordered validation is a process-progression
   stress test, not proof of temporal generalisation.
2. The target definition was not independently documented in the CSV.
3. The sample positive rate cannot be compared directly with the
   production foreign-material ratios in the enterprise presentation.
4. Predictive importance is association, not causality.
5. The near-perfect random-forest result suggests near-deterministic
   setting combinations or regime-specific structure; it is therefore
   retained as a sensitivity model rather than the primary decision model.
6. The threshold is a candidate operating point and requires prospective
   validation before deployment.
