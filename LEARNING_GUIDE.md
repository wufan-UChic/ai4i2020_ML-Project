# Learning guide: understand and explain this project yourself

Read this with the notebook open (`notebooks/ai4i_failure_prediction.ipynb`). Everything here uses numbers the code actually produced (see `results/results.json`). If you can explain each section in your own words, you own the project.

---
## 1. The 60-second version

> "I used a public synthetic manufacturing dataset of 10,000 machine runs where about 3% fail. I asked whether sensor readings can predict failures. Because failures are rare, I judged models with precision-recall metrics rather than accuracy. Because the data are a time-ordered process, I trained on the first 80% and tested on the last 20%, and I kept all preprocessing inside cross-validated pipelines so nothing leaks. A gradient-boosting model reached PR-AUC 0.79 on the held-out period, versus 0.02 for no skill. But I also found it only matched a simple physics rule that the dataset's authors documented, and that most of what it missed were tool-wear failures that are random by construction. So the main lessons are about method and honesty, not about a magic model."

---
## 2. Step-by-step walkthrough (plain English)

**Step 1 - Look at the data.** 10,000 rows, 14 columns, no missing values or duplicates. 339 rows (3.39%) are failures. Two sensors (air and process temperature) are strongly correlated with each other (r = 0.88); rpm and torque are strongly negatively correlated (r = -0.88). Surprise: air temperature at row *n* is almost identical to row *n+1* (autocorrelation 0.999; for shuffled rows it's 0.000). That means the rows are a *process unfolding over time*, not independent draws. Also, 27 rows have a label that disagrees with the failure-mode flags (data-quality problem).

**Step 2 - Define problem and metric before modelling.** Binary classification: will this unit fail? Why decide the metric first? So you can't unconsciously pick the metric that makes your model look good. Accuracy is a trap: "always predict no failure" scores 96.6%. We use PR-AUC to select models.

**Step 3 - Split correctly.** Because rows are time-ordered, I trained on the first 8,000 rows and held out the last 2,000 as the final test (untouched until Step 8). Inside the training period, cross-validation is "forward-chaining": train on rows 1..k, validate on the next block, repeat with bigger k. This copies reality: in deployment you only predict the future. All fitted preprocessing sits inside a Pipeline.

**Step 4 - Explore labels on training data only, and design features.** Three physics-style features: temperature gap `dT` (process minus air), `power` (torque x angular speed) and `strain` (tool wear x torque). I checked on training data that simple threshold rules on these reproduce the heat, power and overstrain failure flags exactly. Lesson: this dataset is synthetic with built-in rules, so high scores are not surprising.

**Step 5 - Baseline, simple, strong models + imbalance handling.** Dummy predictor (the floor), logistic regression, random forest, gradient boosting; three feature sets; four imbalance strategies. 36 configurations, one fair protocol.

**Step 6 - Compare imbalance strategies honestly.** Paired comparison vs doing nothing. Undersampling hurt; class weights didn't improve ranking; SMOTE helped only gradient boosting (modestly). Where they do change things is the precision/recall trade-off at a fixed 0.5 threshold.

**Step 7 - Modest tuning.** Small grids around the best combination per model family; selection rule fixed in advance. Gradient boosting (0.824) vs random forest (0.807) is a +0.017 difference with fold SD 0.039, so not a real winner.

**Step 8 - Threshold and the one-time test.** I picked the threshold (0.613) that maximised F1 on out-of-fold training predictions, retrained on all training rows, then scored the test set once. Result: PR-AUC 0.786, precision 0.933, recall 0.718 (28 caught, 11 missed, 2 false alarms). A no-learning rule reference gets the same recall with perfect precision.

**Step 9 - Interpretation.** Permutation importance (shuffle a feature, see how much performance drops), done inside CV folds, with correlated sensors shuffled together. Most important: torque/rpm (and the derived power), tool wear (and derived strain). Temperature only matters in the fold with heat-dissipation failures.

**Step 10 - Error analysis.** The model catches power and overstrain failures almost perfectly and misses tool-wear failures, which happen at random times in a wear band of 200-240 min.

**Step 11 - Try to prove yourself wrong.** Label shuffling (no skill, good), flags as features (shows what leakage looks like), UDI as feature (didn't help), size-matched random-vs-chronological CV (no measurable inflation), feature-set robustness (dropping absolute temperatures didn't hurt).

**Step 12 - Limitations & next steps.**

---
## 3. Key concepts

**Data leakage.** Information from outside the training data (the test set, the future, or the answer itself) sneaks into model building, so evaluation looks better than reality. Types seen here:
- *Target leakage*: the failure-mode flags (TWF, HDF, PWF, OSF, RNF) are the label broken into causes. Using them as features would be cheating; I used them only after predictions to describe errors.
- *Preprocessing leakage*: fitting a scaler or SMOTE on all data before splitting. Avoided by putting them inside Pipelines so they are re-fit on each training fold.
- *Time leakage*: shuffled CV lets a row's neighbours (almost identical air temperature) sit in training. Avoided with chronological splits.
- *Test-set leakage / tuning on test*: avoided by choosing everything with CV and touching the test set once.

**Class imbalance.** Only ~3.4% positives. Consequences: accuracy misleads; many algorithms favour the majority; metrics based on the positive class are needed. Remedies: *class weights* (make errors on failures count more), *SMOTE* (synthesise new minority rows by interpolating between neighbours - only on training rows!), *undersampling* (discard majority rows), or simply *choose a good threshold*. Often threshold choice does as much as resampling.

**Cross-validation.** Repeatedly split training data into train/validate parts to estimate performance on unseen data and to compare/tune models without using the test set. *Forward-chaining* (TimeSeriesSplit) respects time: always validate on later rows than you trained on. The first folds train on little data, so their scores are noisy.

**PR-AUC (average precision).** Precision = of the alerts, how many were real failures. Recall = of the real failures, how many did we alert on. The precision-recall curve shows the trade-off as you move the threshold; PR-AUC summarises it. A random model scores about the base rate (here 0.02-0.04), so PR-AUC is honest on rare events. ROC-AUC (0.977 here) looks great even for mediocre rare-event models because the huge number of healthy rows makes the false-positive rate tiny.

**Threshold vs ranking.** The model outputs a probability. *Ranking quality* (PR-AUC) is about ordering units by risk. A *threshold* converts probabilities into alerts. Choose it on training out-of-fold predictions, never on test.

**Bootstrap confidence interval.** Resample the test rows with replacement 1,000 times, recompute the metric each time; the middle 95% of values is the interval. It shows how much a small test set (39 failures) can move a metric: PR-AUC 0.786 could plausibly be 0.66-0.89.

**Permutation importance.** Shuffle one feature in validation data and see how much the score drops. Big drop = model relies on it. Pitfalls: correlated features share importance, shuffling one of a correlated pair creates impossible inputs, and importance is not causation.

**Regime shift / distribution shift.** The process changes (here, a block of rows with a small temperature gap and a cluster of heat failures). Models can't predict failure modes they have never seen (fold 2: 0 of 7 heat-dissipation failures caught with none in training).

**Synthetic data caveat.** Labels came from explicit rules plus randomness, so "the model found the rules" is the expected outcome; that proves the pipeline works, not that real failures are predictable.

---
## 4. Ten questions an interviewer might ask, with model answers

**1. Why did you split chronologically instead of randomly?**
The data has no timestamp, but air temperature has lag-1 autocorrelation of 0.999 in row order (0.000 after shuffling), so the rows are a time-ordered process and neighbouring rows are near-duplicates. A random split would put near-copies of validation rows in training, and it doesn't match deployment, where you predict the future. I treated row order as production time, which I flagged as an assumption. Honestly, when I measured it with a size-matched control, random splitting did *not* inflate scores noticeably (ROC-AUC 0.991 chronological vs 0.981 random), so the choice is justified by principle, not by a measured penalty.

**2. Why not accuracy? What is PR-AUC and what's a good value here?**
Only 3.4% of units fail, so predicting "no failure" every time gives 96.6% accuracy and catches nothing. PR-AUC summarises the precision-recall trade-off across thresholds and its no-skill value equals the failure rate: 0.019 on my test period, 0.040 in CV. My final model got 0.786 on the test set (95% CI 0.66-0.89), far above that floor. I also report precision and recall at a specific threshold because a maintenance team needs a yes/no decision.

**3. What is data leakage, and how did you check you didn't have it?**
Leakage is when information the model wouldn't have at prediction time influences training or evaluation. I prevented it by excluding the failure-mode flags (they are the label's components), excluding IDs, doing all scaling/encoding/resampling inside Pipelines refit per fold, using a time-ordered split, and touching the test set once. To check, I shuffled the training labels and reran the whole CV: PR-AUC fell to 0.043, 0.035, 0.045 against a no-skill 0.040, so the pipeline has no skill on noise. I also showed what leakage looks like by feeding the flags in: scores became near-perfect (1.000 in the last fold).

**4. Why did you exclude TWF/HDF/PWF/OSF/RNF from the features?**
They record *why* a unit failed, which is only known after the failure, and the target `Machine failure` is essentially the OR of them. Using them would make the problem trivial and the model useless in practice. I only used them afterwards to analyse which kinds of failures the model catches.

**5. How did you handle class imbalance, and what did you find?**
I compared four strategies inside the CV loop: none, class weights, SMOTE and random undersampling. For ranking quality, undersampling hurt (random forest -0.10 PR-AUC, boosting -0.17), class weights didn't help, and SMOTE helped only gradient boosting (+0.06, better in 11 of 15 paired comparisons, with a large spread). Where they matter is the precision/recall balance at a fixed threshold; I handled that by choosing the threshold on training out-of-fold predictions. SMOTE is done inside the pipeline so synthetic rows never leak into validation. A caveat is that it interpolates in already-engineered feature space.

**6. Your model got PR-AUC 0.79. Is that impressive?**
Less than it sounds. The data are synthetic and the failure rules are documented. A fixed rule with no learning reaches precision 1.0 and the same recall (0.72) on the test period. My model matched it with two extra false alarms. The value is showing that a generic pipeline re-discovers the mechanisms from data and that I can evaluate it honestly, not that it beats physics.

**7. How did you choose between gradient boosting and random forest?**
By a rule I fixed before looking at tuned scores: the highest mean forward-chaining CV PR-AUC. Gradient boosting won (0.824 vs 0.807), but the paired difference was +0.017 with a fold SD of 0.039 and it won only 3 of 5 folds. I say so explicitly: the two are statistically indistinguishable here, and tuned CV scores are slightly optimistic because the same folds select and score them.

**8. Which signals matter, and can you trust that?**
Shuffling torque and rpm together causes the biggest PR-AUC drop (0.743), then tool wear (0.371); at the feature level mechanical power (0.416) and wear x torque (0.222) dominate. Temperature matters only in the fold that contains the heat-dissipation cluster. I shuffle correlated pairs jointly because single shuffles create impossible combinations, and I cross-checked with raw failure-rate plots that match the mechanisms (power extremes, wear threshold, overstrain). Limits: importance isn't causation, and the test period has no heat failures, so temperature importance isn't confirmed out-of-time.

**9. What does your model miss, and can that be fixed?**
Mostly tool-wear failures (1 of 10 caught on test, 5 of 34 out-of-fold) and failures with no recorded cause. The dataset generates tool-wear failures at random inside a 200-240 min wear window; only 13.8% of rows in that window fail. Alerting on all of them would add 601 alerts to catch 32 failures (5.3% precision), so the limit is in the data, not the model. I deliberately didn't retrain after seeing the test errors, since that would contaminate the test set.

**10. How would you apply this to real CVD diamond-growth data?**
I'd treat each growth run as a time series and group by run and by calendar time so no run straddles train and test. I'd work with growth engineers to define the target (cracking, inclusions, defect density...) because label definition and delay matter more than model choice. Features would come from recipe and process physics (pressure, plasma power, substrate temperature, gas ratios, in-situ optical traces). I'd expect rare failures, drifting sensors, missing data, maintenance events and confounders such as reactor-to-reactor differences. So I'd use grouped chronological validation, calibrated probabilities, cost-based thresholds, uncertainty estimates, and the same discipline as here: define the metric first, keep preprocessing in the CV loop, touch the test set once and try to break my own result.

---
## 5. Bonus: other questions you might get

- *What is SMOTE and why inside the CV loop?* It creates synthetic minority points between neighbours; if done before splitting, synthetic points built from validation rows leak into training.
- *Why a bootstrap CI?* The test set has 39 failures; a point estimate alone would overstate certainty.
- *Why is fold 3 special?* Its validation block holds 108 heat-dissipation failures when the model had seen only 7; it stress-tests regime shift.
- *What would you do with another week?* Calibration curves, cost-based thresholds, more forward-chaining splits, survival modelling, SHAP interactions.

---
## 6. Things to double-check yourself before using this in applications

1. Re-run the notebook end to end and confirm the numbers match `results/results.json`.
2. Be able to explain the split choice and the "synthetic data" caveat without notes.
3. Verify the dataset citation details and licence on the UCI page.
4. Edit the AI-assistance paragraph in the README to describe your own role truthfully.
5. Don't claim the model "beats" a baseline it only matched.
