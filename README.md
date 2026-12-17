# Predicting machine failures from process-sensor signals

**Full write-up:** [REPORT.md](REPORT.md) (also as `REPORT.pdf`) | **Dataset:** AI4I 2020 Predictive Maintenance (10,000 units, 3.4% failures) | **Stack:** Python, pandas, NumPy, scikit-learn, imbalanced-learn, Matplotlib

> **Question.** *Can process-sensor signals (temperatures, rotational speed, torque, tool wear, product quality) predict which production units will fail, and which signals matter?* (The question was left blank in my brief, so I defined this one.)

## Headline result (all numbers produced by code in the notebook)

A gradient-boosting model trained on the first 8,000 units and evaluated **once** on the final 2,000 units (39 failures) reached **PR-AUC 0.786 (95% bootstrap CI 0.664-0.887; a no-skill model scores 0.019)**. At a threshold chosen on training data only it had **precision 0.93 and recall 0.72** (28 failures caught, 11 missed, 2 false alarms).

**Important honesty points:**
- The data are **synthetic**, and the failure labels follow explicit rules plus randomness. A fixed rule-based reference (no learning) gets precision 1.00 and the same recall (0.72) on the test period. So the model *re-discovered* the known mechanisms; it did **not** beat the physics. High scores here do not show that real failures are this predictable.
- The missed failures are almost all tool-wear failures that occur at *random* times inside a 200-240 min wear window. Higher recall at high precision is not achievable from these signals, even in principle.
- The test set is small (39 failures), so every test number is uncertain; the two best tree models cannot be told apart.

## Data

`data/ai4i2020.csv`: 10,000 rows, no missing values, no duplicates, no constant columns. Inputs: product quality `Type` (L/M/H), air and process temperature, rotational speed, torque, tool wear. Target: `Machine failure` (339 failures, 3.39%). Five failure-mode flags (`TWF, HDF, PWF, OSF, RNF`) are components of the label and are **never used as features**.

Data-quality finding: the label and the mode flags disagree on 27 rows (18 rows flagged "random failure" but labelled not failed; 9 labelled failed with no recorded cause).

Source and citation: S. Matzka (2020), *Explainable Artificial Intelligence for Predictive Maintenance Applications*, 3rd Int. Conf. on Artificial Intelligence for Industries (AI4I), IEEE; UCI Machine Learning Repository, "AI4I 2020 Predictive Maintenance Dataset". *(Please verify the exact citation details on the UCI page before formal use.)*

![Figure 1](figures/fig1_data_overview.png)

**Key data fact:** the file has no timestamp, but air temperature has lag-1 autocorrelation 0.999 and tool wear 0.931 in row order (0.000 after shuffling), so rows are a *time-ordered process*, not independent samples. I therefore treat `UDI` as production order (an explicit assumption) and split chronologically. One block (UDI ~4000-5000) contains 108 of the 115 heat-dissipation failures, a regime shift that becomes a built-in stress test.

## Method

1. **Metric first.** Accuracy is useless here (always predicting "no failure" scores 96.6%). Model selection uses **PR-AUC** (average precision); reporting adds precision, recall, F1 and balanced accuracy at one threshold chosen on training out-of-fold predictions.
2. **Split.** First 80% of rows = training; last 20% = test, touched once. Inside training: **forward-chaining 5-fold CV** (train on the past, validate on the next block).
3. **No leakage by construction.** Scaling, encoding, and resampling all live inside scikit-learn/imbalanced-learn `Pipeline`s, re-fit on each fold's training rows only.
4. **Features.** Raw sensors, plus three physical combinations: temperature gap `dT`, mechanical `power` (torque x angular speed), and `strain` (wear x torque). Three sets compared: A raw, B raw+physics, C physics only (no absolute temperatures).
5. **Models.** Dummy baseline -> logistic regression -> random forest and histogram gradient boosting; **imbalance handling compared four ways** (none, class weights, SMOTE, random undersampling, all inside the CV loop); modest grid tuning; final model chosen by CV only, with the selection rule declared in advance.
6. **Interpretation** by fold-wise permutation importance (correlated signals permuted jointly) plus model-free failure-rate plots; **error analysis** by failure mode; **stress tests** designed to prove myself wrong.

## Results

**Cross-validation (training period, forward-chaining, mean PR-AUC over 5 folds):**

| Model (tuned) | Features | Imbalance | CV PR-AUC |
|---|---|---|---|
| No-skill baseline | - | - | 0.040 |
| Logistic regression | A raw | none | 0.490 |
| Random forest | C physics | none | 0.807 |
| Gradient boosting (selected) | C physics | SMOTE | 0.824 |

Fold-to-fold SD is about 0.1, and gradient boosting beat random forest by only 0.017 (better in 3 of 5 folds): **I cannot separate the two tree models.**

![Figure 2](figures/fig2_model_comparison.png)

What the comparison shows:
- **Physical feature combinations matter for tree models** (random forest 0.52 -> 0.77 averaged over strategies) but not for logistic regression, which is too linear to express threshold rules.
- **Imbalance handling is not a free win.** Relative to doing nothing, undersampling consistently hurt PR-AUC (random forest -0.10, boosting -0.17), class weights did not improve ranking, and SMOTE helped only boosting (+0.06, better in 11 of 15 paired comparisons, with large spread). Its main effect is on the precision/recall trade-off at a fixed threshold.

**Final held-out test (UDI 8001-10000, 39 failures, base rate 1.95%):**

| Metric | Value (95% bootstrap CI) |
|---|---|
| PR-AUC | 0.786 (0.664-0.887); no-skill 0.019 |
| ROC-AUC | 0.977 (0.959-0.992) |
| Precision at threshold 0.613 | 0.933 (0.833-1.000) |
| Recall at threshold 0.613 | 0.718 (0.571-0.848) |
| F1 / balanced accuracy | 0.812 (0.698-0.903) / 0.858 |
| Confusion (TP/FP/FN/TN) | 28 / 2 / 11 / 1,959 |
| Rule-based reference (no learning) | precision 1.00, recall 0.72 (28 alerts) |

![Figure 3](figures/fig3_performance_and_errors.png)

**Which signals matter?** Permutation importance in CV (PR-AUC drop when shuffled): **torque and rpm together 0.743**, **tool wear 0.371**, temperatures (air+process together) 0.076, product type 0.064. At the engineered-feature level, **power 0.416** and **strain 0.222** dominate. Temperature only matters in the one fold that contains heat-dissipation failures (0.364 there vs <=0.013 elsewhere), and the test period contains none, so the temperature effect could not be confirmed out-of-time.

![Figure 4](figures/fig4_permutation_importance.png)

**Does it make physical sense?** Yes, and by construction. The failure rate in the raw data (Figure 5, `figures/fig5_physical_sanity.png`) shows ~100% failure when the temperature gap is below 8.6 K at low speed, failures at both low and high power, a steep rise above ~200 min of tool wear, and a jump in wear x torque at a different level for each product quality. On the training period, simple rules built from these quantities reproduce the heat, power and overstrain failure flags exactly and explain 86% of all training failures with zero false alarms. That agreement shows the model found the generator's rules, not new physics.

**Where it fails (error analysis).** Out-of-fold recall: power failures 63/65, overstrain 57/61, heat dissipation 96/115, **tool wear 5/34**; unexplained failures 0/7. On test: power 10/10, overstrain 21/21, tool wear 1/10, unexplained 0/2. The missed tool-wear rows look healthy to the model (predicted probability <= 0.08) because failure inside the wear band is random: only 13.8% of training rows in 200-240 min fail, and alerting on every such row would add 601 alerts to catch 32 failures (5.3% precision). The 7 heat-dissipation failures in CV fold 2 were missed because none had ever appeared in training; with only 7 examples the model then caught 96 of 108 in fold 3, thanks to the temperature-gap feature. The 2 false alarms are Type L units just under the overstrain limit (a slightly smooth learned boundary).

## How I tried to prove myself wrong

| Concern | Test | Outcome |
|---|---|---|
| Leakage or bug in the pipeline | Shuffle training labels, rerun the entire CV | PR-AUC 0.043, 0.035, 0.045 (no-skill 0.040): no skill, no leakage detected |
| "Too good" because of label-derived columns | Use failure-mode flags as features | Near-perfect only once every mode was seen in training (fold 5: 1.000); excluded for that reason |
| Row index leaks time information | Add `UDI` as a feature | No gain under either CV style (0.534 vs 0.504 chronological; 0.813 vs 0.810 shuffled). *My expectation that it would help was not confirmed.* |
| Random CV would have been optimistic | Size-matched comparison (same train/validation sizes) | ROC-AUC 0.991 chronological vs 0.981 random: **no measurable inflation found**; the chronological design is justified by principle (deployment, autocorrelation), not by a measured penalty |
| Absolute-temperature drift hurts generalisation | Feature sets A / B / C | PR-AUC 0.631 / 0.801 / 0.824; dropping absolute temperatures did not hurt |
| Winner is noise | Paired fold differences, bootstrap CIs | Tree models indistinguishable; test CI wide |

## Limitations

- **Synthetic data**: results show rule re-discovery, not real-world predictability.
- **Small test set** (39 failures, none heat-dissipation); the bootstrap treats rows as exchangeable, which is only approximate for time-ordered data.
- **Time order is an assumption** based on autocorrelation; there are no timestamps.
- **Label noise** (27 inconsistent rows) and irreducible randomness cap achievable recall.
- **Untuned/unsettled choices**: resampling ratio (0.3), small grids, F1-optimal threshold (treats misses and false alarms as equally costly), 5-fold forward chaining; SMOTE interpolates in engineered-feature space.
- Permutation importance describes what the model uses, not causation; single-signal shuffles of correlated sensors are inflated by unrealistic combinations, so I rely on the joint versions.
- **Data-snooping disclosure:** in my first look at the file I computed summary statistics over all 10,000 rows, including the later test period. No model was fit, tuned or selected with test labels, and all label-based exploration in the notebook uses the training period only.

## Next steps, and what I would do with real CVD diamond-growth data

- Treat each growth run as a **time series with run-level grouping**: validate by run *and* calendar time, never splitting one run across train and test.
- Start from process physics: chamber pressure, microwave/plasma power, substrate temperature, methane/hydrogen ratio, doping gas flow, growth rate, and in-situ optical/pyrometry traces; engineer features with the process scientists, not from a dataset card.
- Define the target with domain experts (cracking, inclusions, defect density, growth-rate collapse); label delay and definition would matter more than the algorithm.
- Expect far fewer failures, drifting sensors, missing data, maintenance events and confounders (reactor-to-reactor differences, seed-crystal quality); use calibrated probabilities, cost-based thresholds with real costs, and report uncertainty.
- Try survival / time-to-failure formulations and monotonic constraints.

## Reproduce

```bash
pip install -r requirements.txt
cd notebooks
jupyter nbconvert --to notebook --execute --inplace ai4i_failure_prediction.ipynb   # ~2.5 min on one CPU core
```
```
data/       ai4i2020.csv (+ source note)
notebooks/  ai4i_failure_prediction.ipynb   (the full analysis, with decision logs)
src/        ai4i_utils.py                   (pipelines, CV, metrics, permutation importance)
figures/    fig1..fig5 (PNG)
results/    results.json (every reported number), stage1_grid.csv, tuning_log.csv
```
All seeds are fixed (`SEED = 42`); re-running reproduces the numbers above.

## AI-assistance note

This project was built with an AI coding assistant (Claude), which wrote and executed the code and drafted the text while working autonomously. Every reported number comes from code that was actually run, and the claims in this README were checked against `results/results.json`.

*(Edit this paragraph to describe your own role accurately: what you reviewed, re-ran, understood, and changed.)*
