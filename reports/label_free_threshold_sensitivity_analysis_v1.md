# DriftDoc: Degradation Threshold Sensitivity Analysis

## 1. Research question

How sensitive are retrospective degradation classification results to the choice of the RMSE degradation threshold?

## 2. Methodology

Threshold = Pre-event mean daily RMSE + k × pre-event daily RMSE standard deviation.

- Pre-event reference days: 7
- Post-event evaluation days: 46
- Reference RMSE mean: 0.526743
- Reference RMSE standard deviation: 0.011174

The label-free alert indicators were held fixed. Only the retrospective RMSE threshold was changed.

## 3. Threshold comparison

| Sigma | Threshold | Degraded days | TP | FP | FN | TN | Precision | Recall | Specificity | F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.5 | 0.543504 | 39.0/46 | 39.0 | 7.0 | 0.0 | 0.0 | 0.8478 | 1.0000 | 0.0000 | 0.9176 |
| 2.0 | 0.549091 | 37.0/46 | 37.0 | 9.0 | 0.0 | 0.0 | 0.8043 | 1.0000 | 0.0000 | 0.8916 |
| 2.5 | 0.554678 | 32.0/46 | 32.0 | 14.0 | 0.0 | 0.0 | 0.6957 | 1.0000 | 0.0000 | 0.8205 |
| 3.0 | 0.560265 | 28.0/46 | 28.0 | 18.0 | 0.0 | 0.0 | 0.6087 | 1.0000 | 0.0000 | 0.7568 |

## 4. Full-period classification

| Sigma | TP | FP | FN | TN | Precision | Recall | Specificity | F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.5 | 39.0 | 9.0 | 0.0 | 5.0 | 0.8125 | 1.0000 | 0.3571 | 0.8966 |
| 2.0 | 37.0 | 11.0 | 0.0 | 5.0 | 0.7708 | 1.0000 | 0.3125 | 0.8706 |
| 2.5 | 32.0 | 16.0 | 0.0 | 5.0 | 0.6667 | 1.0000 | 0.2381 | 0.8000 |
| 3.0 | 28.0 | 20.0 | 0.0 | 5.0 | 0.5833 | 1.0000 | 0.2000 | 0.7368 |

## 5. Interpretation guidance

- Higher sigma produces a higher degradation threshold.
- A higher threshold can reduce the number of days classified as degraded.
- Recall measures the proportion of threshold-defined degraded days detected by label-free alerts.
- Precision measures how many alerts correspond to threshold-defined degraded days.
- Specificity measures how many non-degraded days were correctly not alerted.

Compare all metrics together. Do not select a threshold only because it produces the highest F1-score.

## 6. Limitations

- The reference period contains only seven pre-event days.
- Mean plus k standard deviations is an exploratory thresholding method.
- The alert rule remains unchanged across thresholds.
- Daily observations may exhibit temporal dependence.
- This is retrospective sensitivity analysis, not independent external validation.
- Threshold-defined degradation is an operational evaluation definition, not an absolute ground truth.

## 7. Output artifacts

- `label_free_threshold_sensitivity_v1.csv`
- `label_free_threshold_sensitivity_analysis_v1.md`

The original Stage A, Stage B and previous degradation classification files were not modified.