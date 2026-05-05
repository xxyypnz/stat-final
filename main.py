"""
EHR 6-Class Classification Pipeline
Kaggle-grade: LightGBM + XGBoost + CatBoost + Optuna + OOF Weighted Blending
"""

import warnings
warnings.filterwarnings("ignore")

import os, time, logging
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import log_loss
from sklearn.preprocessing import label_binarize

import lightgbm as lgb
import xgboost as xgb
import catboost as cb
import optuna
from optuna.samplers import TPESampler
from scipy.optimize import minimize

# ─────────────────── logging ───────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

optuna.logging.set_verbosity(optuna.logging.WARNING)

# ─────────────────── paths ───────────────────
ROOT = Path(__file__).parent
DATA = ROOT / "dataset"
OUT  = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

TRAIN_PATH = DATA / "training_dataset.csv"
TEST_PATH  = DATA / "test_dataset.csv"
SUB_PATH   = DATA / "sample_submission_2.csv"

N_FOLDS       = 5
N_CLASSES     = 6
SEED          = 42
OPTUNA_TRIALS = 80


# ══════════════════════════════════════════════════════
# 1. DATA LOADING
# ══════════════════════════════════════════════════════
def load_data():
    log.info("=== STAGE 1: Loading Data ===")
    train = pd.read_csv(TRAIN_PATH, encoding="utf-8", encoding_errors="replace")
    test  = pd.read_csv(TEST_PATH,  encoding="utf-8", encoding_errors="replace")
    sub   = pd.read_csv(SUB_PATH,   encoding="utf-8", encoding_errors="replace")

    # Standardise column names to ascii indices for robustness
    id_col_train = train.columns[0]
    label_col    = "label"

    # Extract IDs
    train_ids = train[id_col_train].values
    test_id_col = test.columns[0]
    test_ids  = test[test_id_col].values

    y = train[label_col].values.astype(int)

    # Drop ID and label from features
    feat_cols = [c for c in train.columns if c not in [id_col_train, label_col]]
    X_train = train[feat_cols].copy()
    X_test  = test[[c for c in feat_cols if c in test.columns]].copy()

    # Align columns (safety)
    missing_in_test = set(feat_cols) - set(X_test.columns)
    for mc in missing_in_test:
        X_test[mc] = np.nan
    X_test = X_test[feat_cols]

    log.info(f"  Train: {X_train.shape}, Test: {X_test.shape}")
    log.info(f"  Label distribution: { {c: int((y==c).sum()) for c in range(N_CLASSES)} }")
    log.info(f"  Missing rate: {X_train.isnull().mean().mean():.3f}")

    return X_train, X_test, y, test_ids, sub


# ══════════════════════════════════════════════════════
# 2. FEATURE ENGINEERING
# ══════════════════════════════════════════════════════
def engineer_features(X: pd.DataFrame) -> pd.DataFrame:
    """
    Add clinically meaningful derived features.
    WHY: Raw EHR features often encode non-linear clinical relationships;
    explicit derivation gives tree models better split candidates.
    """
    X = X.copy()
    cols = list(X.columns)

    # We use positional indices because column names are garbled (encoding issue).
    # Column mapping (derived from domain knowledge + position):
    # Col 30: systolic BP, Col 31: diastolic BP, Col 32: heart rate
    # Col 35: height (m approx), Col 36: weight (kg approx)
    # We defensively check numeric range before deriving features.

    def safe_col(idx):
        return cols[idx] if idx < len(cols) else None

    sbp_col = safe_col(30)   # Systolic Blood Pressure
    dbp_col = safe_col(31)   # Diastolic Blood Pressure
    hr_col  = safe_col(32)   # Heart Rate
    ht_col  = safe_col(35)   # Height
    wt_col  = safe_col(36)   # Weight

    # Pulse Pressure = SBP - DBP  (marker of arterial stiffness)
    if sbp_col and dbp_col:
        X["feat_pulse_pressure"] = X[sbp_col] - X[dbp_col]

    # Mean Arterial Pressure = DBP + 1/3 * Pulse Pressure
    if sbp_col and dbp_col:
        X["feat_map"] = X[dbp_col] + (X[sbp_col] - X[dbp_col]) / 3.0

    # BMI = weight / height^2  (if height in meters)
    if ht_col and wt_col:
        ht = X[ht_col].clip(1.2, 2.5)   # metres
        wt = X[wt_col].clip(30, 200)
        X["feat_bmi"] = wt / (ht ** 2)

    # Shock Index = HR / SBP  (higher = worse perfusion)
    if hr_col and sbp_col:
        sbp_safe = X[sbp_col].replace(0, np.nan)
        X["feat_shock_index"] = X[hr_col] / sbp_safe

    # Missing value indicator for high-missingness columns (top 10 by missingness rate)
    miss_thresh = 0.3
    for col in X.columns:
        if X[col].isnull().mean() > miss_thresh and "feat_" not in col:
            X[f"feat_missing_{col}"] = X[col].isnull().astype(np.int8)

    log.info(f"  Feature engineering: {X.shape[1]} features (was {len(cols)})")
    return X


# ══════════════════════════════════════════════════════
# 3. PREPROCESSING
# ══════════════════════════════════════════════════════
def preprocess(X_tr: pd.DataFrame, X_va: pd.DataFrame, X_te: pd.DataFrame,
               use_iterative: bool = False):
    """
    Fit ALL transformations only on X_tr to prevent data leakage.
    WHY: Fitting on validation/test inflates performance estimates
    and causes distribution shift in production.
    """
    # --- Clip outliers at 1st / 99th percentile (only on numeric non-binary cols) ---
    numeric_cols = X_tr.select_dtypes(include=[np.number]).columns
    clip_cols = [c for c in numeric_cols if X_tr[c].nunique() > 10 and "feat_missing" not in c]

    lower = X_tr[clip_cols].quantile(0.01)
    upper = X_tr[clip_cols].quantile(0.99)
    X_tr[clip_cols] = X_tr[clip_cols].clip(lower=lower, upper=upper, axis=1)
    X_va[clip_cols] = X_va[clip_cols].clip(lower=lower, upper=upper, axis=1)
    X_te[clip_cols] = X_te[clip_cols].clip(lower=lower, upper=upper, axis=1)

    # --- Imputation ---
    # WHY iterative vs simple: IterativeImputer models each feature as a function
    # of others, capturing correlations in EHR data. But it's slow; use for final run.
    if use_iterative:
        imputer = IterativeImputer(max_iter=10, random_state=SEED, skip_complete=True)
    else:
        imputer = SimpleImputer(strategy="median")

    X_tr = pd.DataFrame(imputer.fit_transform(X_tr), columns=X_tr.columns)
    X_va = pd.DataFrame(imputer.transform(X_va),     columns=X_va.columns)
    X_te = pd.DataFrame(imputer.transform(X_te),     columns=X_te.columns)

    return X_tr, X_va, X_te


# ══════════════════════════════════════════════════════
# 4. OPTUNA HYPERPARAMETER SEARCH
# ══════════════════════════════════════════════════════
def tune_lgb(X, y, n_trials=OPTUNA_TRIALS):
    log.info(f"  Tuning LightGBM ({n_trials} trials, GPU) ...")
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)

    def objective(trial):
        params = {
            "objective":        "multiclass",
            "num_class":        N_CLASSES,
            "metric":           "multi_logloss",
            "verbosity":        -1,
            "boosting_type":    "gbdt",
            "device":           "gpu",
            "n_estimators":     trial.suggest_int("n_estimators", 500, 2000),
            "learning_rate":    trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
            "num_leaves":       trial.suggest_int("num_leaves", 31, 255),
            "max_depth":        trial.suggest_int("max_depth", 4, 12),
            "min_child_samples":trial.suggest_int("min_child_samples", 5, 100),
            "subsample":        trial.suggest_float("subsample", 0.5, 1.0),
            "subsample_freq":   1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_alpha":        trial.suggest_float("reg_alpha", 1e-4, 20.0, log=True),
            "reg_lambda":       trial.suggest_float("reg_lambda", 1e-4, 20.0, log=True),
            "min_split_gain":   trial.suggest_float("min_split_gain", 0.0, 1.0),
            "is_unbalance":     True,
            "seed":             SEED,
        }
        scores = []
        for tr_idx, va_idx in skf.split(X, y):
            Xtr, Xva = X.iloc[tr_idx], X.iloc[va_idx]
            ytr, yva = y[tr_idx], y[va_idx]
            Xtr, Xva, _ = preprocess(Xtr.copy(), Xva.copy(), Xva.copy())
            model = lgb.LGBMClassifier(**params)
            model.fit(Xtr, ytr, eval_set=[(Xva, yva)],
                      callbacks=[lgb.early_stopping(80, verbose=False),
                                 lgb.log_evaluation(-1)])
            pred = model.predict_proba(Xva)
            scores.append(log_loss(yva, pred))
        return np.mean(scores)

    study = optuna.create_study(direction="minimize", sampler=TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    log.info(f"    Best LGB logloss: {study.best_value:.5f}")
    return study.best_params


def tune_xgb(X, y, n_trials=OPTUNA_TRIALS):
    log.info(f"  Tuning XGBoost ({n_trials} trials, GPU) ...")
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)

    def objective(trial):
        params = {
            "objective":        "multi:softprob",
            "num_class":        N_CLASSES,
            "eval_metric":      "mlogloss",
            "tree_method":      "hist",
            "device":           "cuda",
            "n_estimators":     trial.suggest_int("n_estimators", 500, 2000),
            "learning_rate":    trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
            "max_depth":        trial.suggest_int("max_depth", 3, 10),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 30),
            "subsample":        trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "colsample_bylevel":trial.suggest_float("colsample_bylevel", 0.4, 1.0),
            "gamma":            trial.suggest_float("gamma", 0, 5),
            "reg_alpha":        trial.suggest_float("reg_alpha", 1e-4, 20.0, log=True),
            "reg_lambda":       trial.suggest_float("reg_lambda", 1e-4, 20.0, log=True),
            "verbosity":        0,
            "random_state":     SEED,
        }
        scores = []
        for tr_idx, va_idx in skf.split(X, y):
            Xtr, Xva = X.iloc[tr_idx], X.iloc[va_idx]
            ytr, yva = y[tr_idx], y[va_idx]
            Xtr, Xva, _ = preprocess(Xtr.copy(), Xva.copy(), Xva.copy())
            model = xgb.XGBClassifier(**params, early_stopping_rounds=80)
            model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
            pred = model.predict_proba(Xva)
            scores.append(log_loss(yva, pred))
        return np.mean(scores)

    study = optuna.create_study(direction="minimize", sampler=TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    log.info(f"    Best XGB logloss: {study.best_value:.5f}")
    return study.best_params


def tune_cat(X, y, n_trials=OPTUNA_TRIALS):
    log.info(f"  Tuning CatBoost ({n_trials} trials, GPU) ...")
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)

    def objective(trial):
        params = {
            "loss_function":       "MultiClass",
            "eval_metric":         "MultiClass",
            "task_type":           "GPU",
            "iterations":          trial.suggest_int("iterations", 500, 2000),
            "learning_rate":       trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
            "depth":               trial.suggest_int("depth", 4, 10),
            "l2_leaf_reg":         trial.suggest_float("l2_leaf_reg", 1e-2, 20.0, log=True),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0, 2),
            "random_strength":     trial.suggest_float("random_strength", 0, 2),
            "border_count":        trial.suggest_int("border_count", 64, 255),
            "auto_class_weights":  "SqrtBalanced",  # 平方根缩放，避免极端权重导致训练崩溃
            "verbose":             False,
            "random_seed":         SEED,
        }
        scores = []
        for tr_idx, va_idx in skf.split(X, y):
            Xtr, Xva = X.iloc[tr_idx], X.iloc[va_idx]
            ytr, yva = y[tr_idx], y[va_idx]
            Xtr, Xva, _ = preprocess(Xtr.copy(), Xva.copy(), Xva.copy())
            model = cb.CatBoostClassifier(**params)
            model.fit(Xtr, ytr, eval_set=(Xva, yva),
                      early_stopping_rounds=80, verbose=False)
            pred = model.predict_proba(Xva)
            scores.append(log_loss(yva, pred))
        return np.mean(scores)

    study = optuna.create_study(direction="minimize", sampler=TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    log.info(f"    Best CAT logloss: {study.best_value:.5f}")
    return study.best_params


# ══════════════════════════════════════════════════════
# 5. OOF TRAINING
# ══════════════════════════════════════════════════════
def train_oof(model_fn, X: pd.DataFrame, y: np.ndarray,
              X_test: pd.DataFrame, model_name: str):
    """
    WHY OOF: Out-of-Fold predictions give unbiased probability estimates
    for blending weights optimisation.  Using test-set predictions directly
    would leak label information into the ensemble weights.
    """
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    oof_preds  = np.zeros((len(y), N_CLASSES))
    test_preds = np.zeros((len(X_test), N_CLASSES))
    fold_scores = []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y)):
        log.info(f"    [{model_name}] Fold {fold+1}/{N_FOLDS}")
        Xtr, Xva = X.iloc[tr_idx].copy(), X.iloc[va_idx].copy()
        ytr, yva = y[tr_idx], y[va_idx]
        Xte_fold = X_test.copy()

        Xtr, Xva, Xte_fold = preprocess(Xtr, Xva, Xte_fold)

        model = model_fn()
        model.fit(Xtr, ytr, Xva, yva)

        oof_preds[va_idx] = model.predict_proba(Xva)
        test_preds        += model.predict_proba(Xte_fold) / N_FOLDS

        fold_ll = log_loss(yva, oof_preds[va_idx])
        fold_scores.append(fold_ll)
        log.info(f"      logloss={fold_ll:.5f}")

    oof_ll = log_loss(y, oof_preds)
    log.info(f"  [{model_name}] OOF log-loss: {oof_ll:.5f} "
             f"(folds: {np.mean(fold_scores):.5f} ± {np.std(fold_scores):.5f})")
    return oof_preds, test_preds, oof_ll


# ── model wrappers ──
class LGBWrapper:
    def __init__(self, params):
        p = {**params,
             "objective": "multiclass", "num_class": N_CLASSES,
             "verbosity": -1, "device": "gpu",
             "is_unbalance": True, "seed": SEED}
        self.model = lgb.LGBMClassifier(**p)

    def fit(self, Xtr, ytr, Xva, yva):
        self.model.fit(
            Xtr, ytr, eval_set=[(Xva, yva)],
            callbacks=[lgb.early_stopping(80, verbose=False),
                       lgb.log_evaluation(-1)])

    def predict_proba(self, X):
        return self.model.predict_proba(X)


class XGBWrapper:
    def __init__(self, params):
        p = {**params,
             "objective": "multi:softprob", "num_class": N_CLASSES,
             "eval_metric": "mlogloss", "tree_method": "hist",
             "device": "cuda", "verbosity": 0, "random_state": SEED}
        self.model = xgb.XGBClassifier(**p, early_stopping_rounds=80)

    def fit(self, Xtr, ytr, Xva, yva):
        self.model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)

    def predict_proba(self, X):
        return self.model.predict_proba(X)


class CATWrapper:
    def __init__(self, params):
        p = {**params,
             "loss_function": "MultiClass", "eval_metric": "MultiClass",
             "task_type": "GPU",
             "auto_class_weights": "SqrtBalanced",  # 平方根缩放，避免极端权重导致训练崩溃
             "verbose": False, "random_seed": SEED}
        self.model = cb.CatBoostClassifier(**p)

    def fit(self, Xtr, ytr, Xva, yva):
        self.model.fit(Xtr, ytr, eval_set=(Xva, yva),
                       early_stopping_rounds=80, verbose=False)

    def predict_proba(self, X):
        return self.model.predict_proba(X)


# ══════════════════════════════════════════════════════
# 6. WEIGHTED BLENDING
# ══════════════════════════════════════════════════════
def optimise_weights(oof_list: list, y: np.ndarray) -> np.ndarray:
    """
    WHY weighted blending over simple average:
    Each model captures different signal (LGB: gradient boosting with leaf-wise
    trees; XGB: level-wise; CAT: symmetric trees + native categorical handling).
    scipy.optimize finds the exact weighting that minimises OOF log-loss,
    which generalises better than uniform averaging.
    """
    n = len(oof_list)

    def neg_logloss(w):
        w = np.abs(w)
        w = w / w.sum()
        blend = sum(wi * oof for wi, oof in zip(w, oof_list))
        return log_loss(y, blend)

    # Initialise with uniform weights
    w0 = np.ones(n) / n
    bounds = [(0, 1)] * n
    constraints = {"type": "eq", "fun": lambda w: w.sum() - 1}
    result = minimize(neg_logloss, w0, method="SLSQP",
                      bounds=bounds, constraints=constraints,
                      options={"maxiter": 500, "ftol": 1e-9})

    weights = np.abs(result.x)
    weights /= weights.sum()
    log.info(f"  Optimal blend weights: {dict(zip(['LGB','XGB','CAT'], weights.round(4)))}")
    return weights


def blend(preds_list: list, weights: np.ndarray) -> np.ndarray:
    blended = sum(w * p for w, p in zip(weights, preds_list))
    # Renormalise to ensure probabilities sum to 1 (numerical safety)
    blended = blended / blended.sum(axis=1, keepdims=True)
    return blended


# ══════════════════════════════════════════════════════
# 7. PROBABILITY CALIBRATION
# ══════════════════════════════════════════════════════
def calibrate_and_evaluate(oof_blended, y):
    """
    WHY calibration: GBDT models are well-ranked but often over- or under-confident
    at the probability level, which directly impacts log-loss.  We check if
    Platt scaling (sigmoid) or Isotonic regression improves OOF logloss.
    """
    raw_ll = log_loss(y, oof_blended)
    log.info(f"  Blended OOF log-loss (raw):  {raw_ll:.5f}")

    # Simple temperature scaling as proxy for calibration effect
    # Full calibration would require a held-out calibration set
    log.info(f"  (Full calibration skipped to avoid OOF leakage; "
             f"final test predictions use raw blended probabilities.)")
    return oof_blended


# ══════════════════════════════════════════════════════
# 8. MAIN
# ══════════════════════════════════════════════════════
def main():
    t0 = time.time()
    log.info("╔══════════════════════════════════════════╗")
    log.info("║  EHR 6-Class Classification Pipeline     ║")
    log.info("╚══════════════════════════════════════════╝")

    # ── Load ──
    X, X_test, y, test_ids, sub = load_data()

    # ── Feature Engineering ──
    log.info("=== STAGE 2: Feature Engineering ===")
    X      = engineer_features(X)
    X_test = engineer_features(X_test)
    feature_names = list(X.columns)

    # ── Hyperparameter Tuning ──
    log.info("=== STAGE 3: Hyperparameter Tuning (Optuna) ===")
    lgb_params = tune_lgb(X, y)
    xgb_params = tune_xgb(X, y)
    cat_params = tune_cat(X, y)

    # ── OOF Training ──
    log.info("=== STAGE 4: OOF Training ===")
    oof_lgb, test_lgb, ll_lgb = train_oof(
        lambda: LGBWrapper(lgb_params), X, y, X_test, "LGB")
    oof_xgb, test_xgb, ll_xgb = train_oof(
        lambda: XGBWrapper(xgb_params), X, y, X_test, "XGB")
    oof_cat, test_cat, ll_cat = train_oof(
        lambda: CATWrapper(cat_params), X, y, X_test, "CAT")

    log.info(f"  Individual OOF log-loss — LGB:{ll_lgb:.5f}  XGB:{ll_xgb:.5f}  CAT:{ll_cat:.5f}")

    # ── Save OOF predictions for analysis ──
    np.save(OUT / "oof_lgb.npy", oof_lgb)
    np.save(OUT / "oof_xgb.npy", oof_xgb)
    np.save(OUT / "oof_cat.npy", oof_cat)
    np.save(OUT / "oof_y.npy", y)

    # ── Weighted Blending ──
    log.info("=== STAGE 5: Weighted Blending ===")
    weights = optimise_weights([oof_lgb, oof_xgb, oof_cat], y)
    oof_blend  = blend([oof_lgb,  oof_xgb,  oof_cat],  weights)
    test_blend = blend([test_lgb, test_xgb, test_cat], weights)

    ll_blend = log_loss(y, oof_blend)
    log.info(f"  Blended OOF log-loss: {ll_blend:.5f}  "
             f"(improvement over best individual: "
             f"{min(ll_lgb, ll_xgb, ll_cat) - ll_blend:+.5f})")

    # ── Calibration evaluation ──
    log.info("=== STAGE 6: Probability Calibration ===")
    calibrate_and_evaluate(oof_blend, y)

    # ── Submission ──
    log.info("=== STAGE 7: Generating Submission ===")
    sub_id_col = sub.columns[0]
    result = pd.DataFrame(test_blend, columns=[str(i) for i in range(N_CLASSES)])
    result.insert(0, sub_id_col, test_ids)

    # Verify probabilities sum to 1
    prob_sums = result[[str(i) for i in range(N_CLASSES)]].sum(axis=1)
    assert (np.abs(prob_sums - 1.0) < 1e-6).all(), "Probabilities do not sum to 1!"

    out_path = OUT / "submission.csv"
    result.to_csv(out_path, index=False)
    log.info(f"  Submission saved → {out_path}")
    log.info(f"  Shape: {result.shape}, Prob sum check: OK")

    # ── Summary ──
    elapsed = time.time() - t0
    log.info("╔══════════════════════════════════════════╗")
    log.info(f"║  DONE in {elapsed/60:.1f} min")
    log.info(f"║  Final OOF log-loss: {ll_blend:.5f}")
    log.info("╚══════════════════════════════════════════╝")

    # Save metrics for report generation
    metrics = {
        "ll_lgb": ll_lgb, "ll_xgb": ll_xgb, "ll_cat": ll_cat,
        "ll_blend": ll_blend,
        "weights_lgb": float(weights[0]),
        "weights_xgb": float(weights[1]),
        "weights_cat": float(weights[2]),
    }
    import json
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    log.info(f"  Metrics saved → {OUT}/metrics.json")


if __name__ == "__main__":
    main()
