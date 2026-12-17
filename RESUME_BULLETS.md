# Resume bullets and cover-letter paragraph

**Read before using.** These describe what the project actually did, using only numbers produced by the notebook. Before putting any line on a resume:
1. Make sure you can explain it (see `LEARNING_GUIDE.md`).
2. Adjust the verbs to reflect *your* real contribution. The code and drafts were produced by an AI assistant working autonomously; do not claim you hand-built it.
3. Keep the caveats (synthetic data, small test set, matched a rule baseline). Interviewers will probe them and honest framing reads as strength.

## Resume bullets (3)

- **Built a leakage-aware ML pipeline in Python** (pandas, scikit-learn, imbalanced-learn) on the 10,000-row AI4I 2020 predictive-maintenance dataset (3.4% failures): chronological train/test split, forward-chaining cross-validation, and all preprocessing and resampling kept inside Pipelines; test set evaluated exactly once.
- **Compared logistic regression, random forest and gradient boosting** across three feature sets and four class-imbalance strategies (none, class weights, SMOTE, undersampling) using PR-AUC; the selected gradient-boosting model scored **0.79 PR-AUC (95% bootstrap CI 0.66-0.89; no-skill 0.02)** with **0.93 precision / 0.72 recall** on 39 held-out failures, matching but not beating a documented physics-rule reference.
- **Stress-tested and interpreted the result:** label-shuffle null test, leakage demonstrations, size-matched random-vs-chronological CV, fold-wise permutation importance and failure-mode error analysis showed that imbalance handling gave little ranking benefit and that missed failures were mostly intrinsically random tool-wear events.

## Cover-letter paragraph (120 words)

For my first-year portfolio project, I built a predictive-maintenance pipeline on the public AI4I 2020 manufacturing dataset, asking whether process-sensor signals can predict failed units. Because failures were rare (3.4%), I judged models with precision-recall metrics rather than accuracy, split the data chronologically, and kept all preprocessing inside cross-validated pipelines to prevent leakage. A gradient-boosting model selected on training data only reached 0.79 PR-AUC on a held-out test period, but I also showed it only matched a simple physics-based rule and that its misses were mostly random tool-wear failures. I used AI coding tools throughout and verified every result by running the code and trying to break it. I would bring this careful, uncertainty-aware approach to real diamond-growth process data.

### Adapting it
- *Great Lakes Crystal Technologies:* swap the last sentence for something like "...to reactor and growth-run data, where failure labels, drift and run-level grouping matter even more." Only say this as a *plan*; you have not worked with CVD data.
- *Open Quantum Initiative / Argonne:* emphasise the careful uncertainty handling, honest negative findings (UDI feature didn't help; random CV showed no measurable inflation) and reproducibility (fixed seeds, results saved to JSON).
