# DriftDoc: Label-Free Component Ablation

## 1. Research question

How does each individual label-free alert component compare with the combined alert system in identifying threshold-defined actual degradation?

## 2. Methodology

- Pre-event reference days: 7
- Reference RMSE mean: 0.526743
- Reference RMSE standard deviation: 0.011174
- Ground-truth threshold: 0.549091
- Threshold definition: mean + 2.0 × standard deviation
- Alert indicators were kept unchanged.
- Every component was evaluated independently.

## 3. Results

| evaluation_period   | component             |   threshold |   days |   TP |   FP |   FN |   TN |   precision |   recall |   specificity |     f1 |
|:--------------------|:----------------------|------------:|-------:|-----:|-----:|-----:|-----:|------------:|---------:|--------------:|-------:|
| full_period         | missingness_only      |      0.5491 |     53 |    0 |    0 |   37 |   16 |      0.0000 |   0.0000 |        1.0000 | 0.0000 |
| full_period         | low_coverage_only     |      0.5491 |     53 |   37 |    9 |    0 |    7 |      0.8043 |   1.0000 |        0.4375 | 0.8916 |
| full_period         | feature_114_only      |      0.5491 |     53 |   37 |    9 |    0 |    7 |      0.8043 |   1.0000 |        0.4375 | 0.8916 |
| full_period         | prediction_shift_only |      0.5491 |     53 |   37 |   11 |    0 |    5 |      0.7708 |   1.0000 |        0.3125 | 0.8706 |
| full_period         | combined_alert        |      0.5491 |     53 |   37 |   11 |    0 |    5 |      0.7708 |   1.0000 |        0.3125 | 0.8706 |
| post_event_only     | missingness_only      |      0.5491 |      0 |    0 |    0 |    0 |    0 |      0.0000 |   0.0000 |        0.0000 | 0.0000 |
| post_event_only     | low_coverage_only     |      0.5491 |      0 |    0 |    0 |    0 |    0 |      0.0000 |   0.0000 |        0.0000 | 0.0000 |
| post_event_only     | feature_114_only      |      0.5491 |      0 |    0 |    0 |    0 |    0 |      0.0000 |   0.0000 |        0.0000 | 0.0000 |
| post_event_only     | prediction_shift_only |      0.5491 |      0 |    0 |    0 |    0 |    0 |      0.0000 |   0.0000 |        0.0000 | 0.0000 |
| post_event_only     | combined_alert        |      0.5491 |      0 |    0 |    0 |    0 |    0 |      0.0000 |   0.0000 |        0.0000 | 0.0000 |

## 4. Interpretation

The experiment compares individual alert components against the same retrospective RMSE-based degradation definition.

A component's standalone performance does not establish causal contribution or independent generalization.

## 5. Limitations

- One dataset and one drift event.
- Seven pre-event reference days.
- Ground truth depends on the operational 2-sigma threshold.
- Daily observations may be temporally dependent.
- Component alerts may be correlated or overlapping.

## 6. Output artifacts

- `label_free_component_ablation_v1.csv`
- `label_free_component_ablation_v1.md`