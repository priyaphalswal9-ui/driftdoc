# Label-Free Degradation Diagnosis: Retrospective Evaluation

## 1. Research objective

Evaluate whether feature-level monitoring, missingness indicators and prediction-distribution monitoring can identify post-event degradation without using target labels during the monitoring stage.

## 2. Experimental protocol

- Stage A generated daily indicators without loading target labels.
- Stage B joined the saved indicators with retrospective ground-truth performance.
- The alert rule was evaluated using the existing saved daily results.
- The evaluation covers the available pre-event validation and post-event periods.

## 3. Alert detection performance

- True positives: **46**
- False positives: **2**
- False negatives: **0**
- True negatives: **5**
- Post-event detection rate: **1.000**
- Pre-event false alarm rate: **0.286**
- Alert precision: **0.958**

### Confusion matrix

|                   |   Predicted alert |   No alert |
|:------------------|------------------:|-----------:|
| Actual post-drift |                46 |          0 |
| Actual pre-drift  |                 2 |          5 |

## 4. Component-wise alert counts

| period               |   missingness_alert |   low_coverage_alert |   feature_114_alert |   prediction_shift_alert |   label_free_alert |
|:---------------------|--------------------:|---------------------:|--------------------:|-------------------------:|-------------------:|
| post-drift           |                   0 |                   46 |                  46 |                       46 |                 46 |
| pre-drift-validation |                   0 |                    0 |                   0 |                        2 |                  2 |

## 5. Daily performance by period

| period               |   days |   total_samples |   mean_daily_rmse |   median_daily_rmse |   mean_daily_mae |   alert_days |
|:---------------------|-------:|----------------:|------------------:|--------------------:|-----------------:|-------------:|
| post-drift           |     46 |          232048 |          0.578923 |            0.581176 |         0.436445 |           46 |
| pre-drift-validation |      7 |           36880 |          0.526743 |            0.524986 |         0.405075 |            2 |

## 6. Interpretation

The combined label-free rule detected 46 of 46 post-event days. It also generated 2 false alerts across 7 pre-event validation days.

The component results show which monitoring signals contributed to the combined alert. Multiple indicators may respond to the same underlying distribution shift; their alert counts should not be interpreted as independent evidence.

## 7. Research limitations

- The pre-event validation period contains only seven days.
- The observed false alarm rate is therefore estimated from a small reference period.
- Prediction-distribution shift does not directly establish performance degradation.
- Prediction standard deviation measures dispersion, not predictive uncertainty.
- The retrospective comparison establishes association, not causality.
- The results do not establish generalization to other datasets or deployment settings.
- Alert thresholds require independent validation before operational use.

## 8. Conclusion

The experiment provides initial evidence that label-free monitoring indicators can identify the observed post-event degradation in this dataset. However, the limited pre-event evaluation window and observed false alarms mean that additional validation is necessary before claiming robust general-purpose detection.

---

Generated from the preserved Stage B evaluation CSV.
