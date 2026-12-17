# Predicting Machine Failures from Process-Sensor Signals: A Leakage-Aware, Time-Respecting Evaluation on the AI4I 2020 Dataset

**Author:** [Your Name] | **Date:** December 2026 | **Code and data:** see repository (`notebooks/ai4i_failure_prediction.ipynb`)

## Abstract

I ask whether process-sensor signals (temperatures, rotational speed, torque, tool wear, product quality) can predict which production units fail, and which signals matter, using the public AI4I 2020 predictive-maintenance dataset (10,000 units, 3.39% failures). Rows show strong temporal autocorrelation, so I use a chronological train/test split with forward-chaining cross-validation, keep all preprocessing inside pipelines, and compare three model families, three feature sets and four class-imbalance strategies. A gradient-boosting model selected using training data only reaches a PR-AUC of 0.786 (95% bootstrap CI 0.664-0.887; no-skill 0.019) on the held-out final 2,000 units, with precision 0.93 and recall 0.72. However, the data are synthetic and a fixed rule taken from the dataset documentation achieves the same recall with perfect precision, so the model re-discovers known mechanisms rather than outperforming them. Missed failures are almost entirely tool-wear failures that are random by construction. I describe six stress tests designed to refute my own conclusions, including two hypotheses that were not confirmed, and discuss how the approach would transfer to real diamond-growth process data.

## 1. Introduction

Predictive maintenance and process-quality monitoring share a common structure: failures are rare, sensor streams drift over time, and an overly optimistic evaluation can make a useless model look excellent. The goal of this project is therefore methodological as much as predictive. I wanted a complete, honest workflow in which the metric is chosen before modelling, preprocessing cannot leak information, the test set is used once, and conclusions are actively challenged.

**Research question.** *Can process-sensor signals predict failed production units, and which signals matter?* (The question was left open in the brief, so I defined it.)

## 2. Data

The AI4I 2020 dataset (Matzka, 2020; UCI Machine Learning Repository) contains 10,000 units with product quality `Type` (L/M/H, 60/30/10%), air and process temperature, rotational speed, torque and tool wear, a binary `Machine failure` label, and five failure-mode flags: tool wear (TWF), heat dissipation (HDF), power (PWF), overstrain (OSF) and random (RNF). The data are synthetic.

**Audit results.** There are no missing values, duplicate rows, duplicate product IDs or constant columns. There are 339 failures (3.39%), so a model that always predicts "no failure" attains 96.6% accuracy and finds nothing. Air and process temperature are strongly correlated (r = 0.88), as are rotational speed and torque (r = -0.88). Rotational speed has 418 IQR outliers, which are physically plausible high-speed, low-torque operating points, so I kept them.

**Four findings that shaped the design.**

1. *The rows are time-ordered.* Lag-1 autocorrelation in row order is 0.999 for air and process temperature and 0.931 for tool wear, but about 0 for speed and torque; shuffling air temperature gives 0.000. Neighbouring rows are therefore near-duplicates, and I treat the row index (`UDI`) as production order. This is an explicit assumption, because there is no timestamp column.
2. *A regime shift exists.* Around rows 4,000-5,000 the process runs with a small temperature gap, and 108 of the 115 heat-dissipation failures occur there (Figure 1).
3. *The failure mechanisms are rule-based.* On the training period, simple thresholds reproduce the HDF, PWF and OSF flags exactly (zero mismatches in either direction) and explain 86.3% of training failures with zero false alarms. Tool-wear failures occur at random inside a 200-240 minute wear band, where only 13.8% of rows fail (2.8% outside the band).
4. *The labels contain inconsistencies.* The label and mode flags disagree on 27 rows: 18 rows flagged as random failures but labelled not failed, and 9 labelled failed with no recorded cause.

![Figure 1. Process drift over production order with the rolling failure rate (training labels only), and failure-mode counts in the training period.](figures/fig1_data_overview.png)

## 3. Methods

**Target, features and exclusions.** The target is `Machine failure` as given. The five failure-mode flags are components of the label and are never used as features; identifiers (`UDI`, `Product ID`) are also excluded. Three feature sets are compared: A (raw sensors and Type), B (A plus three physical combinations), and C (physical combinations without absolute temperatures). The combinations are the temperature gap `dT` = process - air temperature, mechanical `power` = torque x angular speed, and `strain` = tool wear x torque. All are row-wise formulas with no fitted parameters, so they cannot leak.

**Metric.** Because accuracy is misleading at a 3.39% base rate, models are selected on PR-AUC (average precision), whose no-skill value equals the base rate. I additionally report ROC-AUC, and precision, recall, F1 and balanced accuracy at a single threshold chosen from training out-of-fold predictions (the threshold maximising F1).

**Splitting and validation.** The first 8,000 rows form the training period (300 failures) and the last 2,000 rows the test period (39 failures), which is used exactly once. Within training I use 5-fold forward-chaining cross-validation: each fold trains on all earlier rows and validates on the next block of about 1,333 rows. Fold 3 is a built-in stress test: its validation block holds 108 heat-dissipation failures although only 7 such failures appear in its training rows.

**Leakage control.** Scaling, one-hot encoding and resampling are steps of a scikit-learn / imbalanced-learn `Pipeline`, refit on each fold's training rows only; resampling never touches validation rows. Hyper-parameters and the threshold are chosen without the test set.

**Models and imbalance handling.** The ladder is a no-skill dummy, logistic regression, random forest, and histogram gradient boosting, each crossed with three feature sets and four imbalance strategies: none, class weights, SMOTE, and random undersampling (resampling to a minority:majority ratio of 0.3, not tuned). That gives 36 configurations. For each model family I then tuned a small grid around its best (feature set, strategy) combination and selected the finalist with the highest mean CV PR-AUC, a rule fixed before inspecting tuned scores.

**Interpretation.** I use permutation importance computed inside the CV folds (never on the test set), shuffling correlated sensor pairs jointly, together with model-free failure-rate plots against the physical quantities. The failure-mode flags are used only afterwards to describe errors.

**Uncertainty.** Fold-to-fold spread, paired per-fold differences, and a 1,000-resample bootstrap on the test set (rows treated as exchangeable, which is only approximate for time-ordered data).

## 4. Results

### 4.1 Model comparison under forward-chaining CV

| Model (tuned) | Feature set | Imbalance | CV PR-AUC (mean) |
|---|---|---|---|
| No-skill baseline | - | - | 0.040 |
| Logistic regression | A raw | none | 0.490 |
| Random forest | C physics only | none | 0.807 |
| Gradient boosting (selected) | C physics only | SMOTE | 0.824 |

The fold-to-fold standard deviation is about 0.1. Gradient boosting exceeds random forest by only 0.017 (SD of the paired difference 0.039; better in 3 of 5 folds), so the two tree models are statistically indistinguishable. Both exceed logistic regression by 0.32-0.33 in all five folds. Tuned CV scores are mildly optimistic because the same folds select and score the models.

![Figure 2. CV PR-AUC by model, feature set and imbalance strategy (error bars: SD across folds; dashed line: no-skill).](figures/fig2_model_comparison.png)

**Features.** Physical combinations matter for tree models (random forest averaged over strategies: 0.523 on A, 0.767 on B, 0.775 on C; boosting: 0.547, 0.705, 0.718) but not for logistic regression (0.454, 0.423, 0.428), which cannot express two-sided power limits or threshold interactions. Dropping the absolute temperatures (C) never hurt.

**Class imbalance.** Paired differences relative to doing nothing (same model and feature set; 15 comparisons per cell):

| Model | Class weights | SMOTE | Undersampling |
|---|---|---|---|
| Gradient boosting | -0.002 (6/15 better) | **+0.062 (11/15)** | -0.169 (1/15) |
| Random forest | -0.052 (2/15) | -0.027 (5/15) | -0.104 (0/15) |
| Logistic regression | -0.049 (4/15) | -0.040 (3/15) | -0.021 (4/15) |

Undersampling consistently hurt, class weights did not improve ranking, and SMOTE helped only gradient boosting, with a large per-comparison spread (SD 0.081). The strategies mainly change behaviour at a fixed threshold: for logistic regression, class weights raise recall at p >= 0.5 from 0.19 to 0.77 but lower precision from 0.65 to 0.16. Imbalance handling is therefore not a free win; much of its effect is a shift in the probability scale that threshold selection can also provide.

### 4.2 Held-out test (rows 8,001-10,000; 39 failures; base rate 1.95%)

| Metric | Value (95% bootstrap CI) |
|---|---|
| PR-AUC | 0.786 (0.664-0.887); no-skill 0.019 |
| ROC-AUC | 0.977 (0.959-0.992) |
| Precision at threshold 0.613 | 0.933 (0.833-1.000) |
| Recall at threshold 0.613 | 0.718 (0.571-0.848) |
| F1 / balanced accuracy | 0.812 (0.698-0.903) / 0.858 |
| Confusion matrix (TP / FP / FN / TN) | 28 / 2 / 11 / 1,959 |
| Fixed documented-rule reference (no learning) | precision 1.000, recall 0.718, 28 alerts |

The threshold (0.613) was chosen on training out-of-fold predictions, where the model had precision 0.839, recall 0.769 and F1 0.802. Test PR-AUC is below the CV mean (0.824) but within the wide interval; the base rates differ (1.95% vs about 4%), so the two are not directly comparable. The rule reference shows that the model matches the physics on recall and adds two false alarms; it does not exceed it.

![Figure 3. (a) Precision-recall curves for training out-of-fold and test predictions; (b) recall by failure mode (n = number of failures).](figures/fig3_performance_and_errors.png)

## 5. Interpretation

**Which signals matter.** Shuffling torque and speed together reduces CV PR-AUC by 0.743 +/- 0.084 (SD across folds), shuffling tool wear by 0.371 +/- 0.147, temperatures (air and process together) by 0.076 +/- 0.161, and product type by 0.064. At the model-input level power (0.416) and strain (0.222) dominate, followed by speed (0.140), wear (0.111) and the temperature gap (0.071). Single-signal shuffles of correlated sensors are inflated, because they create physically impossible combinations, so I rely on the joint versions. Temperature matters only where heat-dissipation failures occur: the joint air-plus-process drop is 0.364 in fold 3 and at most 0.013 in the other folds. The test period contains no heat-dissipation failures, so this effect could not be confirmed out-of-time.

![Figure 4. Permutation importance in forward-chaining CV: raw sensor signals (left) and model inputs including engineered features (right).](figures/fig4_permutation_importance.png)

**Physical plausibility.** Model-free failure rates (`figures/fig5_physical_sanity.png`) show the mechanisms an engineer would expect: roughly 100% failure when the temperature gap is below 8.6 K at speeds below 1380 rpm; failures at both low (<3500 W) and high (>9000 W) power; a steep rise in failure rate above about 200 minutes of tool wear; and an overstrain jump at a different wear-times-torque level for each product quality. Because the data are synthetic, this agreement confirms the data generator's rules and says nothing about real-process physics.

## 6. Error analysis

| Failure mode | Out-of-fold recall (training CV) | Test recall |
|---|---|---|
| Power (PWF) | 63/65 | 10/10 |
| Overstrain (OSF) | 57/61 | 21/21 |
| Heat dissipation (HDF) | 96/115 | no cases |
| Tool wear (TWF) | 5/34 | 1/10 |
| No recorded cause | 0/7 | 0/2 |
| Random flag (RNF) | 0/1 | no cases |

*Tool-wear failures are effectively irreducible.* Missed tool-wear rows look healthy to the model (predicted probability at most 0.08), 10 of the 11 missed test failures lie in the 200-240 minute band, and in training only 13.8% of rows in that band fail. Alerting on every not-yet-flagged row in the band would add 601 alerts to catch 32 failures (5.3% precision). Recall much above 0.72 at high precision is therefore unattainable from these signals, even in principle.

*Heat-dissipation recall reflects regime novelty.* In fold 2 none of the 7 heat failures were caught because none had appeared in training; in fold 3, having seen only 7, the model caught 96 of 108, which I attribute to the temperature-gap feature. A model cannot predict a failure mode it has never observed, which is the central risk when deploying on new equipment.

*False alarms.* Both test false alarms are Type L units with wear-times-torque of about 10,880-10,900, just under the 11,000 limit, so the learned boundary is slightly smooth. Per-mode test figures rest on 10-21 failures and should not be over-read. I deliberately did not modify the model after viewing these errors, which would have contaminated the test set.

## 7. Trying to prove myself wrong

| Concern | Test | Outcome |
|---|---|---|
| Hidden leakage or a pipeline bug | Shuffle training labels, rerun full CV (3 shuffles) | PR-AUC 0.043, 0.035, 0.045 vs no-skill 0.040: no skill on noise |
| Label-derived columns inflate scores | Use failure-mode flags as features | Per-fold PR-AUC 0.433, 0.570, 0.298, 0.905, 1.000; near-perfect only once every mode appears in training |
| Row index leaks time information | Add `UDI` as a feature | No gain: 0.534 vs 0.504 (chronological), 0.813 vs 0.810 (shuffled). **My hypothesis was not confirmed**; air temperature already encodes time position |
| Random CV would have been optimistic | Compare protocols, with a size-matched control | Naive comparison (0.909 vs 0.824 PR-AUC) is confounded by training size and base rate. Size-matched: ROC-AUC 0.991 chronological vs 0.981 random. **No measurable inflation found** |
| Absolute-temperature drift hurts | Feature sets A / B / C, final model family | PR-AUC 0.631 / 0.801 / 0.824 (fold 3: 0.556 / 0.906 / 0.936) |
| Winner is noise | Paired fold differences; bootstrap CIs | Tree models indistinguishable; test CI wide |
| Scores reflect synthetic rules | Rule-based reference on test | Rule matches model recall with perfect precision |

The chronological protocol is thus justified by principle (deployment predicts the future; rows are autocorrelated) rather than by a measured penalty for random splitting.

## 8. Limitations

1. **Synthetic data.** Performance reflects re-discovery of explicit rules; it does not indicate how predictable real failures are.
2. **Small test set** (39 failures, none heat-dissipation), with a bootstrap that treats rows as exchangeable.
3. **Time order is assumed** from autocorrelation; there are no timestamps.
4. **Label noise** (27 inconsistent rows) and irreducible randomness cap achievable recall.
5. **Untuned choices:** resampling ratio, grid ranges, five-fold forward chaining, and an F1-optimal threshold that weighs misses and false alarms equally. SMOTE interpolates in engineered-feature space and across one-hot columns.
6. **Importance is not causation,** and correlated features share importance.
7. **Data-snooping disclosure.** In my first look at the file I computed summary counts over all 10,000 rows, including the later test period. No model was fit, tuned or selected with test labels, and all label-based exploration in the notebook uses the training period only.

## 9. Transfer to real CVD diamond-growth data, and next steps

Real growth data would differ in ways that make methodological discipline more important than model choice. I would (i) treat each growth run as a time series and validate by run and by calendar time so no run straddles train and test; (ii) build features from recipe and process physics (chamber pressure, plasma power, substrate temperature, gas ratios, in-situ optical or pyrometry traces) together with process scientists; (iii) define the target with domain experts (cracking, inclusions, defect density, growth-rate collapse), accounting for label delay; (iv) expect very few failures, sensor drift, missing data, maintenance-induced regime shifts and confounders such as reactor-to-reactor differences; and (v) use calibrated probabilities, cost-based thresholds with real inspection and failure costs, and report uncertainty throughout. On this dataset, natural extensions are failure-mode-specific models, tests of whether rules can be learned without engineered hints, noise and drift robustness experiments, cost-sensitivity analysis, survival (time-to-failure) formulations, and validation on a second, non-synthetic dataset.

## 10. Reproducibility and AI assistance

All code is in `src/ai4i_utils.py` and the notebook; seeds are fixed (`SEED = 42`), and every number in this report is stored in `results/results.json`. Re-running the notebook (about 2.5 minutes on one CPU core) reproduces them (see `requirements.txt` for versions).

This project was built with an AI coding assistant (Claude), which wrote and executed the code and drafted the text. Every reported number was produced by executed code and checked against `results/results.json`. *(Edit this paragraph to describe your own role accurately.)*

## References

- Matzka, S. (2020). Explainable Artificial Intelligence for Predictive Maintenance Applications. *2020 Third International Conference on Artificial Intelligence for Industries (AI4I)*, IEEE, 69-74.
- AI4I 2020 Predictive Maintenance Dataset. UCI Machine Learning Repository.
- Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic Minority Over-sampling Technique. *Journal of Artificial Intelligence Research*, 16, 321-357.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825-2830.
- Lemaitre, G., Nogueira, F., & Aridas, C. K. (2017). Imbalanced-learn: A Python Toolbox to Tackle the Curse of Imbalanced Datasets in Machine Learning. *Journal of Machine Learning Research*, 18(17), 1-5.

*(Verify citation details before formal use.)*
