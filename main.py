"""
EHR 6-Class Classification Pipeline — Hierarchical Cascade Architecture
Stage 1: Binary (class-0 vs non-0), optimised for minority Recall
Stage 2: 5-class fine classification on non-0 samples only
"""

import warnings
warnings.filterwarnings("ignore")

import time, logging, json
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import log_loss, recall_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
from imblearn.over_sampling import RandomOverSampler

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

# Stage 1: 3-fold（保证每折都有 class-1 样本）
# Stage 2: 5-fold（254个样本，折数多一些降低评估方差）
S1_FOLDS      = 3
S2_FOLDS      = 5
N_CLASSES     = 6
SEED          = 42
OPTUNA_TRIALS = 80

# RandomOverSampler 目标：少数类扩充到此数量（只复制，不插值）
ROS_MIN_SAMPLES = 50


# ══════════════════════════════════════════════════════
# 1. DATA LOADING
# ══════════════════════════════════════════════════════
def load_data():
    log.info("=== STAGE 1: Loading Data ===")
    train = pd.read_csv(TRAIN_PATH, encoding="utf-8", encoding_errors="replace")
    test  = pd.read_csv(TEST_PATH,  encoding="utf-8", encoding_errors="replace")
    sub   = pd.read_csv(SUB_PATH,   encoding="utf-8", encoding_errors="replace")

    id_col   = train.columns[0]
    test_ids = test[test.columns[0]].values
    y        = train["label"].values.astype(int)

    feat_cols = [c for c in train.columns if c not in [id_col, "label"]]
    X_train   = train[feat_cols].copy()
    X_test    = test[[c for c in feat_cols if c in test.columns]].copy()

    for mc in set(feat_cols) - set(X_test.columns):
        X_test[mc] = np.nan
    X_test = X_test[feat_cols]

    log.info(f"  Train: {X_train.shape}, Test: {X_test.shape}")
    log.info(f"  Label dist: { {c: int((y==c).sum()) for c in range(N_CLASSES)} }")
    return X_train, X_test, y, test_ids, sub


# ══════════════════════════════════════════════════════
# 2. FEATURE ENGINEERING
# ══════════════════════════════════════════════════════
def engineer_features(X: pd.DataFrame) -> pd.DataFrame:
    X    = X.copy()
    cols = list(X.columns)

    def sc(i):
        return cols[i] if i < len(cols) else None

    sbp, dbp, hr, ht, wt = sc(30), sc(31), sc(32), sc(35), sc(36)

    if sbp and dbp:
        X["feat_pulse_pressure"] = X[sbp] - X[dbp]
        X["feat_map"]            = X[dbp] + (X[sbp] - X[dbp]) / 3.0
    if ht and wt:
        X["feat_bmi"]         = X[wt].clip(30, 200) / X[ht].clip(1.2, 2.5) ** 2
    if hr and sbp:
        X["feat_shock_index"] = X[hr] / X[sbp].replace(0, np.nan)

    # missing indicators — 在 imputation 之前，填充后信息永久丢失
    for col in cols:
        if X[col].isnull().any():
            X[f"miss_{col}"] = X[col].isnull().astype(np.int8)

    n_miss = sum(1 for c in X.columns if c.startswith("miss_"))
    log.info(f"  Features: {X.shape[1]} (orig={len(cols)}, derived=4, miss={n_miss})")
    return X


# ══════════════════════════════════════════════════════
# 3. PREPROCESSING  (fit only on X_tr)
# ══════════════════════════════════════════════════════
def preprocess(X_tr: pd.DataFrame, X_va: pd.DataFrame, X_te: pd.DataFrame):
    X_tr, X_va, X_te = X_tr.copy(), X_va.copy(), X_te.copy()

    # 1. clip outliers
    num_cols  = X_tr.select_dtypes(include=[np.number]).columns
    clip_cols = [c for c in num_cols
                 if X_tr[c].nunique() > 10 and not c.startswith("miss_")]
    lo, hi = X_tr[clip_cols].quantile(0.01), X_tr[clip_cols].quantile(0.99)
    for df in (X_tr, X_va, X_te):
        df[clip_cols] = df[clip_cols].clip(lower=lo, upper=hi, axis=1)

    # 2. median imputation
    imp  = SimpleImputer(strategy="median")
    cols = X_tr.columns
    X_tr = pd.DataFrame(imp.fit_transform(X_tr), columns=cols)
    X_va = pd.DataFrame(imp.transform(X_va),     columns=cols)
    X_te = pd.DataFrame(imp.transform(X_te),     columns=cols)

    # 3. variance filter
    vt   = VarianceThreshold(threshold=0.01)
    vt.fit(X_tr)
    kept = cols[vt.get_support()]
    return X_tr[kept], X_va[kept], X_te[kept]


# ══════════════════════════════════════════════════════
# 4. RANDOM OVERSAMPLING  (training fold only)
# ══════════════════════════════════════════════════════
def apply_ros(X_tr: pd.DataFrame, y_tr: np.ndarray,
              min_samples: int = ROS_MIN_SAMPLES) -> tuple:
    """
    RandomOverSampler 直接复制少数类样本到 min_samples，不做插值。
    对 class-1（5个样本）比 SMOTE 更安全：不引入噪声，
    配合树模型正则化让模型学习这几个真实样本的共同特征区间。
    """
    counts   = {c: int((y_tr == c).sum()) for c in np.unique(y_tr)}
    strategy = {c: min_samples for c, n in counts.items()
                if 0 < n < min_samples}
    if not strategy:
        return X_tr, y_tr

    ros = RandomOverSampler(sampling_strategy=strategy, random_state=SEED)
    X_aug, y_aug = ros.fit_resample(X_tr.values, y_tr)
    return pd.DataFrame(X_aug, columns=X_tr.columns), y_aug


# ══════════════════════════════════════════════════════
# 5. CLASS WEIGHT UTILS
# ══════════════════════════════════════════════════════
def scale_weights(base_w: np.ndarray, alpha: float) -> np.ndarray:
    """alpha=0 → 全1（无矫正），alpha=1 → 完整 balanced 权重。"""
    return 1.0 + alpha * (base_w - 1.0)


# ══════════════════════════════════════════════════════
# 6. STAGE 1 — BINARY: class-0 vs non-0
#    优化目标：macro recall（优先保证少数类不漏诊）
# ══════════════════════════════════════════════════════

def _s1_objective_score(yva_bin, pred_proba):
    """
    Stage 1 优化目标：最大化 macro recall（等价于最小化其负值）。
    macro recall = (recall_class0 + recall_nonzero) / 2
    优先召回率：漏诊非0类（假阴性）的代价远大于误报（假阳性）。
    不用 log_loss 是因为 log_loss 对概率校准敏感，
    而我们只关心"有没有把非0类识别出来"。
    """
    pred_bin = (pred_proba[:, 1] >= 0.5).astype(int)
    return recall_score(yva_bin, pred_bin, average="macro")


def tune_s1(X, y_bin, n_trials=OPTUNA_TRIALS):
    """Stage 1 调参：二分类，目标最大化 macro recall。"""
    log.info(f"  [S1] Tuning binary classifier ({n_trials} trials) ...")
    skf = StratifiedKFold(n_splits=S1_FOLDS, shuffle=True, random_state=SEED)

    # balanced weight for binary
    cw_bin = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_bin)
    log.info(f"  [S1] Binary class weights: 0→{cw_bin[0]:.2f}, 1→{cw_bin[1]:.2f}")

    def objective(trial):
        # alpha 控制权重力度；S1 少数类召回优先，允许更激进矫正
        alpha = trial.suggest_float("alpha", 0.3, 1.5)
        eff_w = np.clip(scale_weights(cw_bin, alpha), 1e-3, None)

        params = {
            "objective":         "binary",
            "metric":            "binary_logloss",
            "verbosity":         -1,
            "device":            "gpu",
            "n_estimators":      trial.suggest_int("n_estimators", 300, 1500),
            "learning_rate":     trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
            "num_leaves":        trial.suggest_int("num_leaves", 15, 127),
            "max_depth":         trial.suggest_int("max_depth", 3, 8),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 80),
            "subsample":         trial.suggest_float("subsample", 0.5, 1.0),
            "subsample_freq":    1,
            "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_alpha":         trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda":        trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
            "seed":              SEED,
        }
        scores = []
        for tr_idx, va_idx in skf.split(X, y_bin):
            Xtr, Xva = X.iloc[tr_idx], X.iloc[va_idx]
            ytr, yva = y_bin[tr_idx], y_bin[va_idx]
            Xtr, Xva, _ = preprocess(Xtr.copy(), Xva.copy(), Xva.copy())
            Xtr, ytr    = apply_ros(Xtr, ytr)
            model = lgb.LGBMClassifier(**params)
            model.fit(Xtr, ytr,
                      sample_weight=eff_w[ytr],
                      eval_set=[(Xva, yva)],
                      callbacks=[lgb.early_stopping(50, verbose=False),
                                 lgb.log_evaluation(-1)])
            pred = model.predict_proba(Xva)
            scores.append(_s1_objective_score(yva, pred))
        return np.mean(scores)   # macro recall，越大越好

    study = optuna.create_study(direction="maximize",
                                sampler=TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False,
                   catch=(Exception,))
    log.info(f"  [S1] Best macro recall: {study.best_value:.5f}  "
             f"alpha={study.best_params['alpha']:.3f}")
    return study.best_params, cw_bin


def train_s1_oof(X, y_bin, X_test, s1_params, cw_bin):
    """Stage 1 OOF 训练，返回非0类概率 P(non-0)。"""
    log.info("  [S1] OOF training ...")
    skf   = StratifiedKFold(n_splits=S1_FOLDS, shuffle=True, random_state=SEED)
    alpha = s1_params["alpha"]
    eff_w = np.clip(scale_weights(cw_bin, alpha), 1e-3, None)

    params = {k: v for k, v in s1_params.items()
              if k not in ("alpha",)}
    params.update({"objective": "binary", "metric": "binary_logloss",
                   "verbosity": -1, "device": "gpu", "seed": SEED})

    oof_nonzero  = np.zeros(len(y_bin))   # P(non-0) for each train sample
    test_nonzero = np.zeros(len(X_test))
    fold_recalls = []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y_bin)):
        Xtr, Xva = X.iloc[tr_idx].copy(), X.iloc[va_idx].copy()
        ytr, yva = y_bin[tr_idx], y_bin[va_idx]
        Xte_fold = X_test.copy()

        Xtr, Xva, Xte_fold = preprocess(Xtr, Xva, Xte_fold)
        Xtr, ytr = apply_ros(Xtr, ytr)

        model = lgb.LGBMClassifier(**params)
        model.fit(Xtr, ytr,
                  sample_weight=eff_w[ytr],
                  eval_set=[(Xva, yva)],
                  callbacks=[lgb.early_stopping(50, verbose=False),
                             lgb.log_evaluation(-1)])

        oof_nonzero[va_idx]  = model.predict_proba(Xva)[:, 1]
        test_nonzero        += model.predict_proba(Xte_fold)[:, 1] / S1_FOLDS

        pred_bin = (oof_nonzero[va_idx] >= 0.5).astype(int)
        rec = recall_score(yva, pred_bin, average="macro")
        fold_recalls.append(rec)
        log.info(f"    [S1] Fold {fold+1}/{S1_FOLDS}  macro_recall={rec:.4f}")

    oof_pred_bin = (oof_nonzero >= 0.5).astype(int)
    overall_rec  = recall_score(y_bin, oof_pred_bin, average="macro")
    rec0 = recall_score(y_bin, oof_pred_bin, labels=[0], average="macro")
    rec1 = recall_score(y_bin, oof_pred_bin, labels=[1], average="macro")
    log.info(f"  [S1] OOF macro_recall={overall_rec:.4f}  "
             f"recall_class0={rec0:.4f}  recall_nonzero={rec1:.4f}")
    log.info(f"  [S1] Predicted non-0: train={oof_pred_bin.sum()}  "
             f"test={(test_nonzero>=0.5).sum()}")
    return oof_nonzero, test_nonzero


# ══════════════════════════════════════════════════════
# 7. STAGE 2 — 5-CLASS: fine classification on non-0 samples
#    优化目标：macro recall（6个真实类别等权重召回）
# ══════════════════════════════════════════════════════

# Stage 2 的标签空间是 1,2,3,4,5，内部映射到 0,1,2,3,4 训练，输出时还原
S2_LABEL_MAP    = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4}
S2_LABEL_INVMAP = {0: 1, 1: 2, 2: 3, 3: 4, 4: 5}
S2_CLASSES      = 5


def _s2_macro_recall(yva, pred_proba):
    pred = pred_proba.argmax(axis=1)
    return recall_score(yva, pred, average="macro", zero_division=0)


def tune_s2_lgb(X_min, y_min, n_trials=OPTUNA_TRIALS):
    log.info(f"  [S2-LGB] Tuning ({n_trials} trials) ...")
    skf   = StratifiedKFold(n_splits=S2_FOLDS, shuffle=True, random_state=SEED)
    cw    = compute_class_weight("balanced",
                                 classes=np.arange(S2_CLASSES), y=y_min)

    def objective(trial):
        # LGB 保守派：alpha 范围 [0.01, 0.1]，专注多数类精度作为保底
        alpha = trial.suggest_float("alpha", 0.01, 0.1)
        eff_w = scale_weights(cw, alpha)
        params = {
            "objective":         "multiclass",
            "num_class":         S2_CLASSES,
            "verbosity":         -1,
            "device":            "gpu",
            "n_estimators":      trial.suggest_int("n_estimators", 200, 1000),
            "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves":        trial.suggest_int("num_leaves", 15, 63),
            "max_depth":         trial.suggest_int("max_depth", 3, 7),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 30),
            "subsample":         trial.suggest_float("subsample", 0.5, 1.0),
            "subsample_freq":    1,
            "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_alpha":         trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda":        trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
            "seed":              SEED,
        }
        scores = []
        for tr_i, va_i in skf.split(X_min, y_min):
            Xtr, Xva = X_min.iloc[tr_i], X_min.iloc[va_i]
            ytr, yva = y_min[tr_i], y_min[va_i]
            Xtr, Xva, _ = preprocess(Xtr.copy(), Xva.copy(), Xva.copy())
            Xtr, ytr    = apply_ros(Xtr, ytr)
            model = lgb.LGBMClassifier(**params)
            model.fit(Xtr, ytr, sample_weight=eff_w[ytr],
                      eval_set=[(Xva, yva)],
                      callbacks=[lgb.early_stopping(50, verbose=False),
                                 lgb.log_evaluation(-1)])
            scores.append(_s2_macro_recall(yva, model.predict_proba(Xva)))
        return np.mean(scores)

    study = optuna.create_study(direction="maximize",
                                sampler=TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False,
                   catch=(Exception,))
    log.info(f"  [S2-LGB] Best macro_recall={study.best_value:.5f}  "
             f"alpha={study.best_params['alpha']:.3f}")
    return study.best_params, cw


def tune_s2_xgb(X_min, y_min, n_trials=OPTUNA_TRIALS):
    log.info(f"  [S2-XGB] Tuning ({n_trials} trials) ...")
    skf = StratifiedKFold(n_splits=S2_FOLDS, shuffle=True, random_state=SEED)
    cw  = compute_class_weight("balanced",
                               classes=np.arange(S2_CLASSES), y=y_min)

    def objective(trial):
        # XGB 激进派：alpha [0.3, 1.0]，更积极识别少数类
        alpha = trial.suggest_float("alpha", 0.3, 1.0)
        eff_w = scale_weights(cw, alpha)
        params = {
            "objective":         "multi:softprob",
            "num_class":         S2_CLASSES,
            "eval_metric":       "mlogloss",
            "tree_method":       "hist",
            "device":            "cuda",
            "verbosity":         0,
            "random_state":      SEED,
            "n_estimators":      trial.suggest_int("n_estimators", 200, 1000),
            "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "max_depth":         trial.suggest_int("max_depth", 3, 7),
            "min_child_weight":  trial.suggest_int("min_child_weight", 1, 20),
            "subsample":         trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "gamma":             trial.suggest_float("gamma", 0, 3),
            "reg_alpha":         trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda":        trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        }
        scores = []
        for tr_i, va_i in skf.split(X_min, y_min):
            Xtr, Xva = X_min.iloc[tr_i], X_min.iloc[va_i]
            ytr, yva = y_min[tr_i], y_min[va_i]
            Xtr, Xva, _ = preprocess(Xtr.copy(), Xva.copy(), Xva.copy())
            Xtr, ytr    = apply_ros(Xtr, ytr)
            sw_tr, sw_va = eff_w[ytr], eff_w[yva]
            model = xgb.XGBClassifier(**params, early_stopping_rounds=50)
            model.fit(Xtr, ytr, sample_weight=sw_tr,
                      eval_set=[(Xva, yva)],
                      sample_weight_eval_set=[sw_va],
                      verbose=False)
            scores.append(_s2_macro_recall(yva, model.predict_proba(Xva)))
        return np.mean(scores)

    study = optuna.create_study(direction="maximize",
                                sampler=TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False,
                   catch=(Exception,))
    log.info(f"  [S2-XGB] Best macro_recall={study.best_value:.5f}  "
             f"alpha={study.best_params['alpha']:.3f}")
    return study.best_params, cw


def tune_s2_cat(X_min, y_min, n_trials=OPTUNA_TRIALS):
    log.info(f"  [S2-CAT] Tuning ({n_trials} trials) ...")
    skf = StratifiedKFold(n_splits=S2_FOLDS, shuffle=True, random_state=SEED)
    cw  = compute_class_weight("balanced",
                               classes=np.arange(S2_CLASSES), y=y_min)

    def objective(trial):
        # CAT 激进派：alpha [0.3, 1.0]
        alpha  = trial.suggest_float("alpha", 0.3, 1.0)
        eff_w  = scale_weights(cw, alpha)
        cat_cw = list(eff_w.astype(float))
        params = {
            "loss_function":       "MultiClass",
            "eval_metric":         "MultiClass",
            "task_type":           "GPU",
            "verbose":             False,
            "random_seed":         SEED,
            "class_weights":       cat_cw,
            "iterations":          trial.suggest_int("iterations", 200, 1000),
            "learning_rate":       trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "depth":               trial.suggest_int("depth", 3, 7),
            "l2_leaf_reg":         trial.suggest_float("l2_leaf_reg", 1e-2, 10.0, log=True),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0, 2),
            "random_strength":     trial.suggest_float("random_strength", 0, 2),
            "border_count":        trial.suggest_int("border_count", 32, 255),
            "min_data_in_leaf":    trial.suggest_int("min_data_in_leaf", 1, 20),
        }
        scores = []
        for tr_i, va_i in skf.split(X_min, y_min):
            Xtr, Xva = X_min.iloc[tr_i], X_min.iloc[va_i]
            ytr, yva = y_min[tr_i], y_min[va_i]
            Xtr, Xva, _ = preprocess(Xtr.copy(), Xva.copy(), Xva.copy())
            Xtr, ytr    = apply_ros(Xtr, ytr)
            model = cb.CatBoostClassifier(**params)
            model.fit(Xtr, ytr, eval_set=(Xva, yva),
                      early_stopping_rounds=50, verbose=False)
            scores.append(_s2_macro_recall(yva, model.predict_proba(Xva)))
        return np.mean(scores)

    study = optuna.create_study(direction="maximize",
                                sampler=TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False,
                   catch=(Exception,))
    log.info(f"  [S2-CAT] Best macro_recall={study.best_value:.5f}  "
             f"alpha={study.best_params['alpha']:.3f}")
    return study.best_params, cw


# ── Stage 2 model wrappers ──
class S2LGBWrapper:
    def __init__(self, params, cw):
        alpha  = params.get("alpha", 0.05)
        eff_w  = scale_weights(cw, alpha)
        p = {k: v for k, v in params.items() if k != "alpha"}
        p.update({"objective": "multiclass", "num_class": S2_CLASSES,
                  "verbosity": -1, "device": "gpu", "seed": SEED})
        self.params, self.eff_w = p, eff_w

    def fit(self, Xtr, ytr, Xva, yva):
        self.model = lgb.LGBMClassifier(**self.params)
        self.model.fit(Xtr, ytr, sample_weight=self.eff_w[ytr],
                       eval_set=[(Xva, yva)],
                       callbacks=[lgb.early_stopping(50, verbose=False),
                                  lgb.log_evaluation(-1)])

    def predict_proba(self, X):
        return self.model.predict_proba(X)


class S2XGBWrapper:
    def __init__(self, params, cw):
        alpha = params.get("alpha", 0.5)
        eff_w = scale_weights(cw, alpha)
        p = {k: v for k, v in params.items() if k != "alpha"}
        p.update({"objective": "multi:softprob", "num_class": S2_CLASSES,
                  "eval_metric": "mlogloss", "tree_method": "hist",
                  "device": "cuda", "verbosity": 0, "random_state": SEED})
        self.params, self.eff_w = p, eff_w

    def fit(self, Xtr, ytr, Xva, yva):
        self.model = xgb.XGBClassifier(**self.params, early_stopping_rounds=50)
        self.model.fit(Xtr, ytr, sample_weight=self.eff_w[ytr],
                       eval_set=[(Xva, yva)],
                       sample_weight_eval_set=[self.eff_w[yva]],
                       verbose=False)

    def predict_proba(self, X):
        return self.model.predict_proba(X)


class S2CATWrapper:
    def __init__(self, params, cw):
        alpha  = params.get("alpha", 0.5)
        eff_w  = scale_weights(cw, alpha)
        p = {k: v for k, v in params.items() if k not in ("alpha", "class_weights")}
        p.update({"loss_function": "MultiClass", "eval_metric": "MultiClass",
                  "task_type": "GPU", "verbose": False, "random_seed": SEED,
                  "class_weights": list(eff_w.astype(float))})
        self.params = p

    def fit(self, Xtr, ytr, Xva, yva):
        self.model = cb.CatBoostClassifier(**self.params)
        self.model.fit(Xtr, ytr, eval_set=(Xva, yva),
                       early_stopping_rounds=50, verbose=False)

    def predict_proba(self, X):
        return self.model.predict_proba(X)


def train_s2_oof(X_min, y_min, X_test_min,
                 lgb_p, xgb_p, cat_p, cw):
    """
    Stage 2 OOF 训练（只用少数类样本，标签 1-5 映射到 0-4）。
    融合目标：最大化 macro recall（加权 log-loss 作为辅助参考）。
    """
    log.info("  [S2] OOF training (minority samples only) ...")
    skf        = StratifiedKFold(n_splits=S2_FOLDS, shuffle=True, random_state=SEED)
    n_min      = len(y_min)
    n_test_min = len(X_test_min)

    oof_lgb = np.zeros((n_min, S2_CLASSES))
    oof_xgb = np.zeros((n_min, S2_CLASSES))
    oof_cat = np.zeros((n_min, S2_CLASSES))
    test_lgb = np.zeros((n_test_min, S2_CLASSES))
    test_xgb = np.zeros((n_test_min, S2_CLASSES))
    test_cat = np.zeros((n_test_min, S2_CLASSES))

    for fold, (tr_i, va_i) in enumerate(skf.split(X_min, y_min)):
        log.info(f"    [S2] Fold {fold+1}/{S2_FOLDS}")
        Xtr, Xva = X_min.iloc[tr_i].copy(), X_min.iloc[va_i].copy()
        ytr, yva = y_min[tr_i], y_min[va_i]
        Xte_f    = X_test_min.copy()

        Xtr, Xva, Xte_f = preprocess(Xtr, Xva, Xte_f)
        Xtr, ytr        = apply_ros(Xtr, ytr)

        for wrapper_cls, p, oof_arr, test_arr, tag in [
            (S2LGBWrapper, lgb_p, oof_lgb, test_lgb, "LGB"),
            (S2XGBWrapper, xgb_p, oof_xgb, test_xgb, "XGB"),
            (S2CATWrapper, cat_p, oof_cat, test_cat, "CAT"),
        ]:
            m = wrapper_cls(p, cw)
            m.fit(Xtr, ytr, Xva, yva)
            oof_arr[va_i]  = m.predict_proba(Xva)
            test_arr      += m.predict_proba(Xte_f) / S2_FOLDS

        rec = _s2_macro_recall(yva, oof_lgb[va_i] * 0 + oof_xgb[va_i] * 0.5 + oof_cat[va_i] * 0.5)
        log.info(f"      macro_recall(XGB+CAT avg)={rec:.4f}")

    # 融合：macro recall 导向的权重搜索
    def neg_recall(w):
        w = np.abs(w); w /= w.sum()
        blend = w[0]*oof_lgb + w[1]*oof_xgb + w[2]*oof_cat
        return -_s2_macro_recall(y_min, blend)

    res = minimize(neg_recall, [1/3, 1/3, 1/3], method="SLSQP",
                   bounds=[(0,1)]*3,
                   constraints={"type":"eq","fun":lambda w: w.sum()-1},
                   options={"maxiter":300})
    w2 = np.abs(res.x); w2 /= w2.sum()
    log.info(f"  [S2] Blend weights: LGB={w2[0]:.3f} XGB={w2[1]:.3f} CAT={w2[2]:.3f}")

    oof_blend  = w2[0]*oof_lgb  + w2[1]*oof_xgb  + w2[2]*oof_cat
    test_blend = w2[0]*test_lgb + w2[1]*test_xgb + w2[2]*test_cat

    rec_oof = _s2_macro_recall(y_min, oof_blend)
    log.info(f"  [S2] OOF macro_recall (5-class)={rec_oof:.4f}")
    for c in range(S2_CLASSES):
        pred = oof_blend.argmax(axis=1)
        n = (y_min == c).sum()
        r = ((pred == c) & (y_min == c)).sum() / max(n, 1)
        orig_c = S2_LABEL_INVMAP[c]
        log.info(f"    class {orig_c} (n={n}): recall={r:.3f}")

    return oof_blend, test_blend


# ══════════════════════════════════════════════════════
# 8. CASCADE: 合并 Stage1 + Stage2 输出为最终6类概率
# ══════════════════════════════════════════════════════
def cascade_proba(p_nonzero: np.ndarray,
                  p_s2: np.ndarray) -> np.ndarray:
    """
    最终概率合成：
        P(class=0)   = P_S1(is_zero)  = 1 - p_nonzero
        P(class=c)   = P_S1(non-zero) × P_S2(c | non-zero)   for c in 1..5

    数学上：各类概率之和 = (1-p_nonzero) + p_nonzero * sum(P_S2) = 1，自动归一。
    """
    n = len(p_nonzero)
    out = np.zeros((n, N_CLASSES))
    out[:, 0] = 1.0 - p_nonzero
    for s2_idx, orig_c in S2_LABEL_INVMAP.items():
        out[:, orig_c] = p_nonzero * p_s2[:, s2_idx]
    # 数值安全归一化
    out = out / out.sum(axis=1, keepdims=True)
    return out


# ══════════════════════════════════════════════════════
# 9. MAIN
# ══════════════════════════════════════════════════════
def main():
    t0 = time.time()
    log.info("╔══════════════════════════════════════════════╗")
    log.info("║  EHR Pipeline — Hierarchical Cascade         ║")
    log.info("╚══════════════════════════════════════════════╝")

    X, X_test, y, test_ids, sub = load_data()

    log.info("=== STAGE 2: Feature Engineering ===")
    X      = engineer_features(X)
    X_test = engineer_features(X_test)

    # ── Stage 1 准备：二值标签 ──
    y_bin = (y > 0).astype(int)   # 0 → 0，非0 → 1
    log.info(f"  Binary: class-0={( y_bin==0).sum()}  non-0={( y_bin==1).sum()}")

    log.info("=== STAGE 3a: Stage-1 Tuning (binary, recall-first) ===")
    s1_params, cw_bin = tune_s1(X, y_bin)

    log.info("=== STAGE 3b: Stage-1 OOF Training ===")
    oof_nonzero, test_nonzero = train_s1_oof(X, y_bin, X_test, s1_params, cw_bin)

    # ── Stage 2 准备：只取少数类样本，标签映射 1-5 → 0-4 ──
    min_mask   = y > 0
    X_min      = X[min_mask].reset_index(drop=True)
    y_min      = np.array([S2_LABEL_MAP[c] for c in y[min_mask]])

    # 测试集：用 Stage 1 预测为非0的样本进 Stage 2
    test_min_mask = test_nonzero >= 0.5
    X_test_min    = X_test[test_min_mask].reset_index(drop=True)
    log.info(f"  S2 train samples: {len(X_min)}  "
             f"S2 test candidates: {test_min_mask.sum()}")
    log.info(f"  S2 label dist: { {S2_LABEL_INVMAP[c]: int((y_min==c).sum()) for c in range(S2_CLASSES)} }")

    log.info("=== STAGE 4a: Stage-2 Tuning (5-class, recall-first) ===")
    lgb_p, cw_s2 = tune_s2_lgb(X_min, y_min)
    xgb_p, _     = tune_s2_xgb(X_min, y_min)
    cat_p, _     = tune_s2_cat(X_min, y_min)

    log.info("=== STAGE 4b: Stage-2 OOF Training ===")
    oof_s2_min, test_s2_min = train_s2_oof(
        X_min, y_min, X_test_min, lgb_p, xgb_p, cat_p, cw_s2)

    # ── 合并为最终6类概率 ──
    log.info("=== STAGE 5: Cascade Merge ===")
    # 训练集：所有样本的非0概率 + 少数类样本的 S2 概率
    s2_full = np.zeros((len(y), S2_CLASSES))
    s2_full[min_mask] = oof_s2_min
    train_final = cascade_proba(oof_nonzero, s2_full)

    # 测试集：Stage 2 概率对应 test_min_mask 位置
    s2_test_full = np.zeros((len(X_test), S2_CLASSES))
    s2_test_full[test_min_mask] = test_s2_min
    test_final = cascade_proba(test_nonzero, s2_test_full)

    # 诊断
    pred_cls = train_final.argmax(axis=1)
    dist = {c: int((pred_cls==c).sum()) for c in range(N_CLASSES)}
    log.info(f"  Train argmax distribution: {dist}")
    for c in range(N_CLASSES):
        n = (y==c).sum()
        if n == 0: continue
        rec = ((pred_cls==c) & (y==c)).sum() / n
        log.info(f"    class {c} (n={n:5d}): recall={rec:.3f}")

    ll_unweighted = log_loss(y, train_final)
    cw6 = compute_class_weight("balanced", classes=np.arange(N_CLASSES), y=y)
    ll_weighted   = log_loss(y, train_final, sample_weight=cw6[y])
    log.info(f"  OOF log-loss: unweighted={ll_unweighted:.5f}  weighted={ll_weighted:.5f}")

    # ── Submission ──
    log.info("=== STAGE 6: Generating Submission ===")
    sub_id_col = sub.columns[0]
    result = pd.DataFrame(test_final, columns=[str(i) for i in range(N_CLASSES)])
    result.insert(0, sub_id_col, test_ids)

    prob_sums = result[[str(i) for i in range(N_CLASSES)]].sum(axis=1)
    assert (np.abs(prob_sums - 1.0) < 1e-6).all(), "Probabilities do not sum to 1!"

    out_path = OUT / "submission.csv"
    result.to_csv(out_path, index=False)
    log.info(f"  Submission → {out_path}  shape={result.shape}")

    elapsed = time.time() - t0
    log.info("╔══════════════════════════════════════════════╗")
    log.info(f"║  DONE in {elapsed/60:.1f} min")
    log.info(f"║  OOF unweighted log-loss: {ll_unweighted:.5f}")
    log.info("╚══════════════════════════════════════════════╝")

    metrics = {
        "ll_unweighted": ll_unweighted,
        "ll_weighted":   ll_weighted,
        "s1_alpha":      s1_params.get("alpha"),
        "s2_lgb_alpha":  lgb_p.get("alpha"),
        "s2_xgb_alpha":  xgb_p.get("alpha"),
        "s2_cat_alpha":  cat_p.get("alpha"),
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    log.info(f"  Metrics → {OUT}/metrics.json")


if __name__ == "__main__":
    main()
