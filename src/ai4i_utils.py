"""
ai4i_utils.py
=============
Helper functions for the AI4I 2020 predictive-maintenance project.

Everything that is reused across notebook sections lives here so the notebook
stays readable. Each function has a plain-English explanation of WHAT it does
and WHY it is written that way.

Key leakage-prevention principle used throughout:
    every step that LEARNS something from data (scaling, one-hot categories,
    resampling, the model itself) lives inside a scikit-learn / imbalanced-learn
    Pipeline, so it is re-fit on the training part of each CV fold only.
"""

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# imblearn's Pipeline is a drop-in replacement for sklearn's that also allows
# *resampling* steps. Resampling happens only when fitting, never when
# predicting, and only on the training part of each fold -> no leakage.
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler

SEED = 42  # one global seed so every run gives identical numbers

# Short, code-friendly column names (the raw file has spaces and units).
RAW_RENAME = {
    "UDI": "UDI",
    "Product ID": "pid",
    "Type": "Type",
    "Air temperature [K]": "air",
    "Process temperature [K]": "proc",
    "Rotational speed [rpm]": "rpm",
    "Torque [Nm]": "torque",
    "Tool wear [min]": "wear",
    "Machine failure": "fail",
}
FAILURE_MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]  # label-derived: NEVER features
RAW_SIGNALS = ["air", "proc", "rpm", "torque", "wear"]

# Three feature sets, compared in the notebook:
#   A_raw          : exactly what the sensors give us (+ product quality Type)
#   B_raw+physics  : raw + three physically-motivated combinations
#   C_physics_only : physics features, WITHOUT the absolute temperatures
#                    (tests whether absolute air temperature, which drifts over
#                    time, hurts generalisation)
FEATURE_SETS = {
    "A_raw": (["air", "proc", "rpm", "torque", "wear"], ["Type"]),
    "B_raw+physics": (
        ["air", "proc", "rpm", "torque", "wear", "dT", "power", "strain"],
        ["Type"],
    ),
    "C_physics_only": (["rpm", "torque", "wear", "dT", "power", "strain"], ["Type"]),
}


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------
def load_data(path):
    """Read the CSV, give columns short names, and verify rows are in UDI order.

    Why check the order: the whole chronological-split decision rests on the
    assumption that row order (UDI) is production order.
    """
    df = pd.read_csv(path).rename(columns=RAW_RENAME)
    assert df["UDI"].is_monotonic_increasing, "rows must be in UDI order"
    return df


# --------------------------------------------------------------------------
# Feature engineering (stateless -> cannot leak)
# --------------------------------------------------------------------------
def add_physics_features(X):
    """Add three physically-motivated features computed ROW BY ROW.

    dT     = process temp - air temp [K]   (how well heat is dissipated)
    power  = torque * angular speed [W]    (mechanical power; omega = rpm*2*pi/60)
    strain = tool wear * torque [min*Nm]   (proxy for cumulative mechanical load)

    Because each value uses only that row's own inputs (nothing is estimated
    from other rows) this step cannot leak information between train and test.
    """
    X = X.copy()
    X["dT"] = X["proc"] - X["air"]
    X["power"] = X["torque"] * X["rpm"] * 2 * np.pi / 60.0
    X["strain"] = X["wear"] * X["torque"]
    return X


# --------------------------------------------------------------------------
# Model / pipeline factory
# --------------------------------------------------------------------------
def make_estimator(model, class_weight=None, seed=SEED):
    """Return an unfitted estimator with sensible, modest default settings."""
    if model == "dummy":
        # 'prior' always outputs the training class frequency: the "no skill" baseline.
        return DummyClassifier(strategy="prior")
    if model == "logreg":
        return LogisticRegression(max_iter=3000, C=1.0, class_weight=class_weight, random_state=seed)
    if model == "rf":
        return RandomForestClassifier(
            n_estimators=200, min_samples_leaf=3, class_weight=class_weight, n_jobs=1, random_state=seed
        )
    if model == "hgb":
        # early_stopping=False: sklearn's early stopping carves out a RANDOM
        # validation slice, which would leak across time-ordered rows and is
        # unreliable with so few positives. We fix max_iter instead.
        return HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.1,
            max_leaf_nodes=15,
            early_stopping=False,
            class_weight=class_weight,
            random_state=seed,
        )
    raise ValueError(model)


def build_pipeline(model, imbalance="none", feature_set="A_raw", seed=SEED, **model_params):
    """Assemble: features -> scale/encode -> [resampler] -> model.

    imbalance : 'none' | 'class_weight' | 'smote' | 'undersample'
    model_params : hyper-parameters forwarded to the model step.
    """
    num_cols, cat_cols = FEATURE_SETS[feature_set]

    # ColumnTransformer: scale numeric columns, one-hot encode the Type letter.
    # StandardScaler is only *needed* by logistic regression; it is harmless for trees.
    prep = ColumnTransformer(
        [
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ],
        sparse_threshold=0,
    )

    steps = [("features", FunctionTransformer(add_physics_features)), ("prep", prep)]

    # Resamplers use sampling_strategy=0.3 meaning "minority = 30% of majority".
    # A fully balanced 1:1 ratio is more extreme; 0.3 is a deliberate middle
    # ground that I did NOT tune (documented as a limitation).
    if imbalance == "smote":
        steps.append(("sampler", SMOTE(sampling_strategy=0.3, k_neighbors=5, random_state=seed)))
    elif imbalance == "undersample":
        steps.append(("sampler", RandomUnderSampler(sampling_strategy=0.3, random_state=seed)))
    elif imbalance not in ("none", "class_weight"):
        raise ValueError(imbalance)

    est = make_estimator(model, class_weight="balanced" if imbalance == "class_weight" else None, seed=seed)
    est.set_params(**model_params)
    steps.append(("model", est))
    return ImbPipeline(steps)


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def threshold_metrics(y, p, thr):
    """Precision / recall / F1 / balanced accuracy for hard predictions p >= thr."""
    pred = (p >= thr).astype(int)
    return {
        "threshold": float(thr),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "balanced_acc": float(balanced_accuracy_score(y, pred)),
        "tp": int(((pred == 1) & (y == 1)).sum()),
        "fp": int(((pred == 1) & (y == 0)).sum()),
        "fn": int(((pred == 0) & (y == 1)).sum()),
        "tn": int(((pred == 0) & (y == 0)).sum()),
    }


def best_f1_threshold(y, p):
    """Threshold that maximises F1 on the given (out-of-fold) predictions."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    i = int(np.nanargmax(f1))
    return float(thr[i]), float(f1[i])


def bootstrap_ci(y, p, metric=average_precision_score, n_boot=1000, seed=SEED):
    """95% percentile bootstrap CI: resample rows with replacement, recompute metric.

    Why: the test set has few positives, so a single number would look more
    certain than it is. Caveat: assumes rows are exchangeable, which is only
    approximately true for time-ordered data.
    """
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:  # metric undefined without positives
            continue
        vals.append(metric(y[idx], p[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# --------------------------------------------------------------------------
# Cross-validation helpers
# --------------------------------------------------------------------------
def cv_evaluate(pipe, X, y, cv):
    """Fit a fresh clone of `pipe` on each training fold, score on its validation fold.

    Returns per-fold PR-AUC (average precision) + ROC-AUC, and the pooled
    out-of-fold probability vector (NaN for rows that were never validated,
    e.g. the first block in forward-chaining CV).
    """
    oof = np.full(len(y), np.nan)
    fold_ap, fold_roc = [], []
    for tr_idx, va_idx in cv.split(X):
        m = clone(pipe).fit(X.iloc[tr_idx], y.iloc[tr_idx])
        p = m.predict_proba(X.iloc[va_idx])[:, 1]
        oof[va_idx] = p
        fold_ap.append(average_precision_score(y.iloc[va_idx], p))
        fold_roc.append(roc_auc_score(y.iloc[va_idx], p))
    return {"fold_ap": fold_ap, "fold_roc": fold_roc, "oof": oof}


def summarise_cv(res, y):
    """Collapse a cv_evaluate result into one row of comparable numbers."""
    mask = ~np.isnan(res["oof"])
    yv, pv = y.values[mask], res["oof"][mask]
    thr_best, f1_best = best_f1_threshold(yv, pv)
    at05 = threshold_metrics(yv, pv, 0.5)
    return {
        "cv_ap_mean": float(np.mean(res["fold_ap"])),
        "cv_ap_std": float(np.std(res["fold_ap"], ddof=1)),
        "cv_ap_no_fold3": float(np.mean([a for i, a in enumerate(res["fold_ap"]) if i != 2])),
        "cv_roc_mean": float(np.mean(res["fold_roc"])),
        "pooled_ap": float(average_precision_score(yv, pv)),
        "best_f1": f1_best,
        "recall@0.5": at05["recall"],
        "precision@0.5": at05["precision"],
        "balacc@0.5": at05["balanced_acc"],
    }


# --------------------------------------------------------------------------
# Permutation importance, computed inside CV folds (never on the test set)
# --------------------------------------------------------------------------
def _model_matrix(fitted, X):
    """Apply every NON-final step (skipping resamplers) and return (matrix, names).

    Used to permute *engineered* features (dT, power, strain) after they exist.
    """
    Z = X
    for name, step in fitted.steps[:-1]:
        if hasattr(step, "fit_resample"):  # resamplers only act during fit
            continue
        Z = step.transform(Z)
    names = list(fitted.named_steps["prep"].get_feature_names_out())
    return np.asarray(Z), names


def permutation_importance_cv(pipe, X, y, cv, raw_groups, n_repeats=5, seed=SEED):
    """Permutation importance of (a) RAW sensor signals and (b) engineered features.

    How: for each forward-chaining fold, fit on the training part, then on the
    validation part shuffle one signal (or a group of signals jointly, using the
    same row permutation so their mutual correlation is kept) and measure how
    much PR-AUC drops. Big drop = the model relies on that signal.

    Raw-level permutation happens BEFORE feature engineering, so shuffling `rpm`
    also changes `power` etc. -> it answers "which sensor SIGNALS matter?".
    """
    rng = np.random.default_rng(seed)
    rows = []
    for k, (tr_idx, va_idx) in enumerate(cv.split(X)):
        m = clone(pipe).fit(X.iloc[tr_idx], y.iloc[tr_idx])
        Xv, yv = X.iloc[va_idx].reset_index(drop=True), y.iloc[va_idx].values
        base = average_precision_score(yv, m.predict_proba(Xv)[:, 1])

        # (a) raw-signal level: groups is a dict name -> list of raw columns
        for gname, cols in raw_groups.items():
            for r in range(n_repeats):
                perm = rng.permutation(len(Xv))
                Xp = Xv.copy()
                Xp[cols] = Xv[cols].values[perm]  # same permutation for all cols in the group
                drop = base - average_precision_score(yv, m.predict_proba(Xp)[:, 1])
                rows.append({"level": "raw", "feature": gname, "fold": k, "repeat": r, "drop": drop})

        # (b) engineered-feature level: permute columns of the model matrix
        Zv, names = _model_matrix(m, Xv)
        est = m.steps[-1][1]
        for j, nm in enumerate(names):
            for r in range(n_repeats):
                Zp = Zv.copy()
                Zp[:, j] = Zv[rng.permutation(len(Zv)), j]
                drop = base - average_precision_score(yv, est.predict_proba(Zp)[:, 1])
                rows.append({"level": "model", "feature": nm.split("__", 1)[1], "fold": k, "repeat": r, "drop": drop})
    return pd.DataFrame(rows)
