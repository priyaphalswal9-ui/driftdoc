# Delayed-Feedback Sensitivity: Research Results

## 1. Executive summary

This experiment evaluates how delayed access to outcome labels affects rolling bias recalibration in a post-drift tabular regression setting.

The evaluation covers **32 days**, from **2023-12-07** to **2024-01-07**, with **158,561 observations**.

Across all four tested feedback delays, rolling recalibration reduces RMSE relative to the frozen baseline. However, its advantage over fixed recalibration becomes smaller as feedback delay increases. The rolling-versus-fixed comparison is inconclusive at 3- and 7-day delays.

## 2. Research question

How does delayed availability of ground-truth labels influence the effectiveness and uncertainty of rolling bias recalibration after model performance degradation?

The tested label delays are 0, 1, 3 and 7 days.

## 3. Experimental protocol

- A frozen group-aware baseline model is used.
- Initial fixed calibration uses 23–29 November 2023.
- The initial fixed correction is +0.165455.
- Evaluation runs from 7 December 2023 through 7 January 2024.
- Rolling calibration uses the three previous complete days whose labels are available.
- At the start of day t, the latest available label date is t minus (delay + 1) days.
- The rolling window contains the three complete available days immediately preceding that cutoff.
- No current-day or future labels are used.
- The experiment is a retrospective simulation of label availability, not a live deployment.

The daily report contains 32 evaluation dates for each of the four delay settings.

## 4. Aggregate performance results

RMSE improvements are defined as baseline RMSE minus recalibrated RMSE. Rolling-versus-fixed improvement is fixed RMSE minus rolling RMSE. Positive values favor rolling.

| label_delay_days | evaluation_days | evaluation_samples | original_rmse | fixed_rmse | rolling_rmse | rolling_rmse_improvement | rolling_vs_fixed_rmse_improvement | original_mae | fixed_mae | rolling_mae | rolling_mae_improvement |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.000000 | 32.000000 | 158561.000000 | 0.575286 | 0.555404 | 0.553466 | 0.021820 | 0.001938 | 0.433021 | 0.443242 | 0.439535 | -0.006515 |
| 1.000000 | 32.000000 | 158561.000000 | 0.575286 | 0.555404 | 0.553865 | 0.021421 | 0.001539 | 0.433021 | 0.443242 | 0.440250 | -0.007229 |
| 3.000000 | 32.000000 | 158561.000000 | 0.575286 | 0.555404 | 0.554915 | 0.020371 | 0.000489 | 0.433021 | 0.443242 | 0.442090 | -0.009069 |
| 7.000000 | 32.000000 | 158561.000000 | 0.575286 | 0.555404 | 0.556434 | 0.018852 | -0.001030 | 0.433021 | 0.443242 | 0.445729 | -0.012708 |

### Interpretation

Rolling RMSE improvement decreases from 0.021820 at zero-day delay to 0.018852 at seven-day delay.

The rolling RMSE difference between seven-day and zero-day feedback delay is **0.002967**.

Rolling recalibration improves RMSE relative to the frozen baseline at every tested delay. However, rolling MAE is worse than baseline MAE in the aggregate results. This indicates a metric trade-off rather than universal error improvement.

## 5. Daily consistency and correction behaviour

The following counts report how many evaluation days show rolling recalibration outperforming the stated comparator.

| label_delay_days | evaluation_days | rolling_better_than_baseline_days | rolling_better_than_fixed_days | mean_rolling_correction | std_rolling_correction |
| --- | --- | --- | --- | --- | --- |
| 0.000000 | 32.000000 | 32.000000 | 26.000000 | 0.153912 | 0.051525 |
| 1.000000 | 32.000000 | 32.000000 | 25.000000 | 0.156088 | 0.052557 |
| 3.000000 | 32.000000 | 32.000000 | 22.000000 | 0.161282 | 0.052861 |
| 7.000000 | 32.000000 | 29.000000 | 19.000000 | 0.173721 | 0.046975 |

Daily counts describe consistency across these observed evaluation dates. They are not independent statistical tests.

## 6. Paired moving-block bootstrap

The paired bootstrap uses 10,000 repetitions and 7-day contiguous temporal blocks. The same sampled date indices are used across delay settings and methods.

Confidence intervals are 95% percentile intervals. The probability-positive column is the empirical fraction of bootstrap replicates with a positive comparison.

| comparison | point_estimate | ci_95_lower | ci_95_upper | probability_positive |
| --- | --- | --- | --- | --- |
| delay_0_recovery_improvement | 0.021820 | 0.010388 | 0.032793 | 1.000000 |
| delay_0_rolling_vs_fixed | 0.001938 | 0.001183 | 0.003491 | 1.000000 |
| delay_1_recovery_improvement | 0.021421 | 0.010057 | 0.032421 | 1.000000 |
| delay_1_rolling_vs_fixed | 0.001539 | 0.000404 | 0.003351 | 0.994500 |
| delay_3_recovery_improvement | 0.020371 | 0.008604 | 0.031775 | 1.000000 |
| delay_3_rolling_vs_fixed | 0.000489 | -0.001643 | 0.002918 | 0.735700 |
| delay_7_recovery_improvement | 0.018852 | 0.004198 | 0.031833 | 0.999900 |
| delay_7_rolling_vs_fixed | -0.001030 | -0.005010 | 0.002124 | 0.276100 |
| delay_7_vs_delay_0_rmse | 0.002967 | 0.000322 | 0.007375 | 0.998400 |

### Interpretation

The bootstrap intervals support RMSE recovery relative to the frozen baseline for all four delays. Rolling outperforms fixed recalibration at 0- and 1-day delays under this 7-day-block procedure. The rolling-versus-fixed intervals cross zero at 3- and 7-day delays.

The empirical bootstrap proportion is not a posterior probability and should not be interpreted as a p-value.

## 7. Block-length sensitivity

To assess dependence on the bootstrap block-length choice, the analysis was repeated with 3-, 7- and 14-day blocks, using 10,000 repetitions per block length.

| block_length_days | comparison | point_estimate | ci_95_lower | ci_95_upper | probability_positive |
| --- | --- | --- | --- | --- | --- |
| 3 | delay_0_recovery_improvement | 0.021820 | 0.013920 | 0.029638 | 1.000000 |
| 3 | delay_0_rolling_vs_fixed | 0.001938 | 0.001011 | 0.003194 | 0.999800 |
| 3 | delay_1_recovery_improvement | 0.021421 | 0.013467 | 0.029299 | 1.000000 |
| 3 | delay_1_rolling_vs_fixed | 0.001539 | 0.000322 | 0.002979 | 0.992200 |
| 3 | delay_3_recovery_improvement | 0.020371 | 0.012064 | 0.028678 | 1.000000 |
| 3 | delay_3_rolling_vs_fixed | 0.000489 | -0.001388 | 0.002445 | 0.743200 |
| 3 | delay_7_recovery_improvement | 0.018852 | 0.008912 | 0.028318 | 1.000000 |
| 3 | delay_7_rolling_vs_fixed | -0.001030 | -0.003961 | 0.001601 | 0.260300 |
| 3 | delay_7_vs_delay_0_rmse | 0.002967 | 0.000525 | 0.006214 | 0.998100 |
| 7 | delay_0_recovery_improvement | 0.021820 | 0.010388 | 0.032793 | 1.000000 |
| 7 | delay_0_rolling_vs_fixed | 0.001938 | 0.001183 | 0.003491 | 1.000000 |
| 7 | delay_1_recovery_improvement | 0.021421 | 0.010057 | 0.032421 | 1.000000 |
| 7 | delay_1_rolling_vs_fixed | 0.001539 | 0.000404 | 0.003351 | 0.994500 |
| 7 | delay_3_recovery_improvement | 0.020371 | 0.008604 | 0.031775 | 1.000000 |
| 7 | delay_3_rolling_vs_fixed | 0.000489 | -0.001643 | 0.002918 | 0.735700 |
| 7 | delay_7_recovery_improvement | 0.018852 | 0.004198 | 0.031833 | 0.999900 |
| 7 | delay_7_rolling_vs_fixed | -0.001030 | -0.005010 | 0.002124 | 0.276100 |
| 7 | delay_7_vs_delay_0_rmse | 0.002967 | 0.000322 | 0.007375 | 0.998400 |
| 14 | delay_0_recovery_improvement | 0.021820 | 0.010473 | 0.031411 | 1.000000 |
| 14 | delay_0_rolling_vs_fixed | 0.001938 | 0.001234 | 0.003244 | 1.000000 |
| 14 | delay_1_recovery_improvement | 0.021421 | 0.010113 | 0.030794 | 1.000000 |
| 14 | delay_1_rolling_vs_fixed | 0.001539 | 0.000534 | 0.002977 | 1.000000 |
| 14 | delay_3_recovery_improvement | 0.020371 | 0.008493 | 0.029534 | 1.000000 |
| 14 | delay_3_rolling_vs_fixed | 0.000489 | -0.001293 | 0.002068 | 0.513800 |
| 14 | delay_7_recovery_improvement | 0.018852 | 0.004022 | 0.029528 | 1.000000 |
| 14 | delay_7_rolling_vs_fixed | -0.001030 | -0.004516 | 0.000090 | 0.028900 |
| 14 | delay_7_vs_delay_0_rmse | 0.002967 | 0.001521 | 0.006953 | 1.000000 |

### Interpretation

The recovery comparisons remain positive across all tested block lengths and delays. The rolling-versus-fixed advantage is consistently supported at 0- and 1-day delays, while comparisons at 3 and 7 days remain inconclusive.

The estimated difference between seven-day and zero-day rolling RMSE remains positive across all three block lengths.

The point estimates do not change with block length; only the bootstrap uncertainty estimates change.

Fourteen-day blocks require particular caution because the evaluation contains only 32 days, leaving relatively few effectively independent temporal blocks.

### Original-period point estimates

| label_delay_days | original_period_recovery | original_period_rolling_vs_fixed |
| --- | --- | --- |
| 0.000000 | 0.021820 | 0.001938 |
| 1.000000 | 0.021421 | 0.001539 |
| 3.000000 | 0.020371 | 0.000489 |
| 7.000000 | 0.018852 | -0.001030 |

## 8. Main research findings

1. **Recovery under delayed feedback:** Rolling recalibration reduces RMSE relative to the frozen baseline at all tested feedback delays.
2. **Delay-related reduction:** The observed RMSE recovery decreases as label delay increases.
3. **Short-delay rolling advantage:** Rolling recalibration outperforms fixed recalibration at zero- and one-day delays across all tested bootstrap block lengths.
4. **Longer-delay uncertainty:** Evidence is insufficient to establish rolling superiority over fixed recalibration at three- and seven-day delays.
5. **Metric trade-off:** RMSE recovery does not imply improvement in MAE.

## 9. Limitations

- The evaluation covers only 32 days; conclusions may not generalize to longer operational periods.
- The 14-day block analysis has relatively few effective temporal blocks.
- The study uses one dataset and one frozen baseline model.
- The delayed-feedback experiment is a retrospective simulation, not a live online deployment.
- The tested delays and rolling-window length do not cover all possible feedback and calibration policies.
- RMSE and MAE respond differently to recalibration; both should be reported.
- Bootstrap intervals quantify uncertainty under the chosen resampling procedure, not all sources of uncertainty.

## 10. Reproducibility and source reports

- `reports/delayed_feedback_sensitivity_daily_group_aware.csv`
- `reports/delayed_feedback_sensitivity_summary_group_aware.csv`
- `reports/delayed_feedback_bootstrap_summary.csv`
- `reports/delayed_feedback_bootstrap_distributions.csv`
- `reports/delayed_feedback_block_sensitivity_summary.csv`
- `reports/delayed_feedback_block_sensitivity_point_estimates.csv`

The source CSV files are retained independently. This document is a consolidated interpretation of those outputs and does not rerun or modify the experiments.

---

**Research caution:** These findings are specific to the current dataset, frozen model, calibration protocol and evaluation period. They should not be generalized beyond the tested setting without further validation.