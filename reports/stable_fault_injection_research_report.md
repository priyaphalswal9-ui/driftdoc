# DriftDoc: Stable-Period Fault-Injection Evaluation

## 1. Experimental objective

This experiment evaluates whether DriftDoc's label-free monitoring components respond to controlled faults in a group-aware pre-event validation period.

The clean-control scenario provides a paired baseline. The categorical monitoring extension is evaluated separately to determine whether categorical-distribution changes can be detected independently of prediction-shift alerts.

## 2. Experimental setup

- Reference: group-aware training split (147,523 rows).
- Monitoring: group-aware validation split (36,880 rows).
- Monitoring period: 7 daily windows, 16–22 November 2023.
- Scenarios: clean control, missingness, numeric shift, categorical shift and combined fault.
- Detection: label-free monitoring indicators.
- Ground truth: whether an injected modification affected at least one row on a given date.
- Categorical feature: binary feature at index 221.
- Categorical test: chi-square comparison of reference and daily category counts, with a minimum effect-size condition.

## 3. Overall detection results

| Scenario | Fault days | Alert days | Recall | Precision |
|---|---:|---:|---:|---:|
| clean_control | 0 | 3 | N/A | 0.000 |
| missingness | 7 | 7 | 1.000 | 1.000 |
| numeric_shift | 7 | 7 | 1.000 | 1.000 |
| categorical_shift | 7 | 7 | 1.000 | 1.000 |
| combined_fault | 7 | 7 | 1.000 | 1.000 |

Recall is not applicable to clean control because it contains no positive fault days. Precision remains defined because three alerts occurred without injected faults.

The overall alert metric is not sufficient to attribute detection to a particular component. Component-level results are therefore reported separately.

## 4. Paired comparison against clean control

| Scenario | Additional alert days | Shared alert days |
|---|---:|---:|
| missingness | 4 | 3 |
| numeric_shift | 4 | 3 |
| categorical_shift | 4 | 3 |
| combined_fault | 4 | 3 |

## 5. Component-wise detection

| Scenario | Missingness | Low coverage | Feature 114 | Prediction shift | Categorical | Overall |
|---|---:|---:|---:|---:|---:|---:|
| missingness | 0 | 7 | 0 | 7 | 0 | 7 |
| numeric_shift | 0 | 0 | 0 | 7 | 0 | 7 |
| categorical_shift | 0 | 0 | 0 | 3 | 7 | 7 |
| combined_fault | 0 | 0 | 0 | 7 | 7 | 7 |

## 6. Categorical detector analysis

The reference category-0 proportion was approximately 1.1402%. The categorical intervention increased the daily category-0 proportion to approximately 9–10%.

| Scenario | Categorical alerts | Prediction-shift alerts | Categorical-only days | Mean category-0 proportion | Mean absolute effect |
|---|---:|---:|---:|---:|---:|
| clean_control | 0/7 | 3/7 | 0/7 | 0.0107 | 0.0017 |
| missingness | 0/7 | 7/7 | 0/7 | 0.0107 | 0.0017 |
| numeric_shift | 0/7 | 7/7 | 0/7 | 0.0107 | 0.0017 |
| categorical_shift | 7/7 | 3/7 | 4/7 | 0.0990 | 0.0876 |
| combined_fault | 7/7 | 7/7 | 0/7 | 0.0994 | 0.0880 |

### Interpretation

- Clean control produced 0/7 categorical alerts.
- Categorical fault produced 7/7 categorical alerts.
- Combined fault produced 7/7 categorical alerts.
- During categorical fault, 4/7 days had a categorical alert without a simultaneous prediction-shift alert.

This is preliminary evidence that the categorical component contributes a distinct monitoring signal in this experiment.

## 7. Clean-control false alerts

- Overall alert days: 3/7.
- Overall alert rate: 0.429.
- Categorical alert days: 0/7.
- Prediction-shift alert days: 3/7.

The observed clean-control alerts were associated with prediction-shift monitoring. The categorical detector did not add alerts during this seven-day clean period.

## 8. Other fault-component observations

### Missingness

The missingness intervention activated the low-coverage component. The missingness-specific alert remained inactive, suggesting that the current response was primarily driven by coverage degradation.

### Numeric shift

The numeric intervention activated prediction-shift monitoring. The tested numerical feature changes propagated into the model's prediction distribution.

### Categorical shift

The categorical intervention activated the categorical distribution detector on all seven monitoring days. Four days did not have a simultaneous prediction-shift alert.

### Combined fault

The combined intervention activated both categorical and prediction-shift monitoring.

## 9. Metric and evaluation caveats

The fault scenarios inject faults on all seven monitoring days. There are consequently no fault-free days within those scenario-specific rows from which to estimate specificity. Specificity is undefined when TN + FP equals zero; a stored value of zero in this case must not be interpreted as measured zero specificity.

The overall alert metric can include alerts already present in clean control. Paired comparisons and component-level results are therefore important for attribution.

## 10. Research limitations

1. The monitoring period contains only seven daily windows.
2. Three clean-control days produce overall alerts.
3. The experiments use one dataset and one trained model.
4. Daily fault presence is a coarse ground-truth definition; it does not evaluate cell-level or feature-level localization.
5. Categorical detector threshold sensitivity has not yet been comprehensively evaluated.
6. Multiple-testing correction across daily windows has not been established in this experiment.
7. Validation is a group-aware pre-event split, not a fully separate post-event temporal regime.
8. These results do not establish generalization to other datasets, models, categorical features or fault magnitudes.

## 11. Conclusion

The stable-period fault-injection experiment provides preliminary evidence that the monitoring system responds to the tested missingness and numerical interventions through low-coverage and prediction-shift indicators.

The categorical extension detected the injected categorical distribution change on all seven validation days, while producing no categorical alerts in the seven clean-control days. It also produced categorical-only alerts on four of the seven categorical-fault days.

These results support the value of a dedicated categorical monitoring component within this controlled setup. However, the short validation period and limited fault scenarios prevent broader generalization.

Further work should include longer clean monitoring periods, multiple fault magnitudes, threshold sensitivity analysis, multiple-testing treatment, feature-level localization and evaluation on additional datasets and models.
