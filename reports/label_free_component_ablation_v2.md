# DriftDoc: Label-Free Component Ablation

## 1. Research Objective

This experiment evaluates the individual contribution of label-free monitoring components to retrospective actual degradation detection.

## 2. Experimental Protocol

- Pre-event reference days: 7
- Post-event monitoring days: 46
- Reference RMSE mean: 0.526743
- Reference RMSE standard deviation: 0.011174
- Actual degradation threshold: 0.549091
- Actual degradation definition: daily RMSE > pre-event mean + 2 × pre-event sample standard deviation.
- The same retrospective degradation threshold is used for every component.

## 3. Actual Degradation Distribution

- Pre-event degraded days: 0/7
- Post-event degraded days: 37/46

## 4. Component Ablation Results

| evaluation_period   | component             |   days_evaluated |   degraded_days |   TP |   FP |   FN |   TN |   precision |   recall |   specificity |     f1 |
|:--------------------|:----------------------|-----------------:|----------------:|-----:|-----:|-----:|-----:|------------:|---------:|--------------:|-------:|
| full_period         | missingness_only      |               53 |              37 |    0 |    0 |   37 |   16 |      0.0000 |   0.0000 |        1.0000 | 0.0000 |
| full_period         | low_coverage_only     |               53 |              37 |   37 |    9 |    0 |    7 |      0.8043 |   1.0000 |        0.4375 | 0.8916 |
| full_period         | feature_114_only      |               53 |              37 |   37 |    9 |    0 |    7 |      0.8043 |   1.0000 |        0.4375 | 0.8916 |
| full_period         | prediction_shift_only |               53 |              37 |   37 |   11 |    0 |    5 |      0.7708 |   1.0000 |        0.3125 | 0.8706 |
| full_period         | combined_alert        |               53 |              37 |   37 |   11 |    0 |    5 |      0.7708 |   1.0000 |        0.3125 | 0.8706 |
| post_event_only     | missingness_only      |               46 |              37 |    0 |    0 |   37 |    9 |      0.0000 |   0.0000 |        1.0000 | 0.0000 |
| post_event_only     | low_coverage_only     |               46 |              37 |   37 |    9 |    0 |    0 |      0.8043 |   1.0000 |        0.0000 | 0.8916 |
| post_event_only     | feature_114_only      |               46 |              37 |   37 |    9 |    0 |    0 |      0.8043 |   1.0000 |        0.0000 | 0.8916 |
| post_event_only     | prediction_shift_only |               46 |              37 |   37 |    9 |    0 |    0 |      0.8043 |   1.0000 |        0.0000 | 0.8916 |
| post_event_only     | combined_alert        |               46 |              37 |   37 |    9 |    0 |    0 |      0.8043 |   1.0000 |        0.0000 | 0.8916 |

## 5. Interpretation

Each component is evaluated independently against the same actual degradation labels.
The full-period evaluation includes both pre-event and post-event days. The post-event-only evaluation measures detection among post-event observations, but contains no non-degraded post-event days if all post-event days exceed the selected threshold.

A component with identical metrics to another component may produce overlapping alerts on this dataset. This does not establish that the components are universally redundant.

The results are retrospective and dataset-specific. They do not establish causal contribution or generalization to unseen datasets.

## 6. Limitations

- Only seven pre-event reference days are available.
- Daily observations may not be statistically independent.
- The 2-sigma threshold is a chosen retrospective operational definition, not a universal degradation boundary.
- Ablation metrics do not by themselves establish the value of combining components in other environments.

## 7. Output Files

- CSV: `label_free_component_ablation_v2.csv`
- Report: `label_free_component_ablation_v2.md`