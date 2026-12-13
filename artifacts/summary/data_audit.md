# Data Audit

## Dataset profile

- Raw shape: 2,798 records x 24 columns.
- Analysis shape after removing constant and identical columns: 2,798 records x 20 columns.
- Missing cells: 0.
- Full duplicate rows: 242.
- Rows in duplicate feature groups: 476.
- Duplicate feature groups: 234.
- Groups with conflicting Y values: 0.

## Target

| Y | Records | Sample rate |
|---:|---:|---:|
| 0 | 2,051 | 73.30% |
| 1 | 747 | 26.70% |

The sample positive rate is not a production defect-rate estimate.

## Removed variables

- `TFT grinding times`
- `CF2 Grinding speed`
- `Down water knife 2 Pressure`
- `Up Feeding knife pressure`

## Ordered process progression

- Pearson correlation between CSV row position and CF2-B usage: 0.9686.
- Spearman correlation: 1.0000.
- Strictly non-decreasing: True.

The CSV has no timestamp. Ordered blocks are therefore a stress test
across the observed process progression, not proof of temporal order.

## CF2-B usage thresholds

| Threshold | Below: n | Below: Y=1 | At/above: n | At/above: Y=1 |
|---:|---:|---:|---:|---:|
| 50,000 | 1,294 | 3.55% | 1,504 | 46.61% |
| 53,761 | 1,764 | 7.94% | 1,034 | 58.70% |
| 60,000 | 1,966 | 12.87% | 832 | 59.38% |

## Validation blocks

| Block | Records | Y=1 rate | CF2-B range |
|---:|---:|---:|---:|
| 1 | 560 | 1.79% | 548-33,109 |
| 2 | 559 | 5.90% | 33,111-49,301 |
| 3 | 561 | 14.97% | 49,303-53,548 |
| 4 | 558 | 42.47% | 53,550-70,418 |
| 5 | 560 | 68.39% | 70,424-99,992 |

## Modelling implications

1. Remove the constant and three duplicate columns before modelling.
2. Keep identical feature vectors in the same cross-validation group.
3. Report grouped cross-validation and ordered backtesting separately.
4. Do not interpret feature importance as causal effects.
5. Use PR-AUC and class-specific metrics rather than accuracy alone.
