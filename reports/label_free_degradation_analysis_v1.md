# DriftDoc: Actual Degradation Classification

## 1. Research question

Do label-free monitoring alerts correspond to days when observed model RMSE exceeds a threshold derived from the pre-event reference period?

## 2. Method

Degradation threshold = pre-event mean daily RMSE + 2.0 × pre-event daily RMSE standard deviation.

- Pre-event reference days: 7
- Post-event evaluation days: 46
- Reference RMSE mean: 0.526743
- Reference RMSE standard deviation: 0.011174
- Degradation threshold: 0.549091

A day is classified as degraded when its observed daily RMSE is strictly greater than this threshold.

## 3. Full-period classification

| TP | FP | FN | TN | precision | recall | specificity | f1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 37 | 11 | 0 | 5 | 0.77083 | 1.00000 | 0.31250 | 0.87059 |

## 4. Post-event classification

| TP | FP | FN | TN | precision | recall | specificity | f1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 37 | 9 | 0 | 0 | 0.80435 | 1.00000 | 0.00000 | 0.89157 |

- Post-event days above threshold: 37/46
- Post-event alert days: 46/46

## 5. Period-level performance

| period | days | degraded_days | alert_days | mean_rmse | median_rmse | mean_mae |
| --- | --- | --- | --- | --- | --- | --- |
| post-drift | 46 | 37 | 46 | 0.57892 | 0.58118 | 0.43645 |
| pre-drift-validation | 7 | 0 | 2 | 0.52674 | 0.52499 | 0.40508 |

## 6. Component-wise alert counts

| period | missingness_alert | low_coverage_alert | feature_114_alert | prediction_shift_alert | label_free_alert |
| --- | --- | --- | --- | --- | --- |
| post-drift | 0 | 46 | 46 | 46 | 46 |
| pre-drift-validation | 0 | 0 | 0 | 2 | 2 |

## 7. Timing

- First post-event alert: 2023-11-23
- First post-event degraded day: 2023-11-23
- First degradation date minus first alert date: 0 calendar days

## 8. Post-event indicator correlations with RMSE

| indicator | spearman_rho | p_value | days |
| --- | --- | --- | --- |
| avg_numeric_missingness_pct | 0.80919 | 0.00000 | 46 |
| feature_114_coverage_pct | -0.19778 | 0.18765 | 46 |
| low_coverage_feature_count | 0.54022 | 0.00011 | 46 |
| prediction_mean | 0.89208 | 0.00000 | 46 |
| prediction_std | -0.83250 | 0.00000 | 46 |
| prediction_ks_stat | 0.61258 | 0.00001 | 46 |
| mean_feature_ks_stat | -0.02362 | 0.87618 | 46 |
| fraction_features_ks_ge_0_20 | 0.06529 | 0.66639 | 46 |

Spearman correlations are descriptive associations. They do not establish causality. The p-values are exploratory and are not adjusted for multiple comparisons.

## 9. Limitations

- The reference period contains only seven pre-event days.
- Mean plus two standard deviations is an exploratory threshold.
- Daily RMSE is an observed retrospective metric, not available during Stage A.
- This analysis evaluates correspondence, not causal attribution.
- The alert rule and degradation threshold have not been independently calibrated.
- Correlations across daily observations may be affected by temporal dependence.
- External dataset validation is still required.

## 10. Interpretation

This analysis separates event detection from actual performance-degradation classification. The resulting confusion matrices should be interpreted against the explicit RMSE threshold defined above, not merely against the pre-event/post-event date boundary.

## 11. Output

- `label_free_degradation_classification_v1.csv`
- `label_free_degradation_analysis_v1.md`

Both files were generated from the existing evaluation CSV. Stage A and Stage B were not rerun.
