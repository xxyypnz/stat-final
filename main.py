"""
EHR 6-Class Classification Pipeline - Hierarchical Cascade Architecture
Stage 1: Binary (class-0 vs non-0)
         Objective: minimise weighted FN (w <= 1/n_c for c in 1-5)
         Hard constraint: recall(class-0) >= S1_C0_RECALL_MIN
Stage 2: 6-class on Stage-1 survivors (~900 class-0 + ~254 non-0)
         Objective: maximise weighted minority recall (w <= 1/n_c, c in 1-5 only)
"""

import warnings
warnings.filterwarnings("ignore")

import time, logging, json, os, pickle
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import log_loss, recall_score
from sklearn.utils.class_weight import compute_class_weight

import lightgbm as lgb
import xgboost as xgb
import catboost as cb
import optuna
from optuna.samplers import TPESampler
from scipy.optimize import minimize
from sklearn.dummy import DummyClassifier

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
CACHE_DIR = OUT / "checkpoints"
CACHE_DIR.mkdir(exist_ok=True)
CACHE_VERSION = "resume_v1_casefirst_20260522"
FORCE_REBUILD = os.environ.get("PIPELINE_FORCE_REBUILD", "0") == "1"

TRAIN_PATH = DATA / "training_dataset.csv"
TEST_PATH  = DATA / "test_dataset.csv"
SUB_PATH   = DATA / "sample_submission_2.csv"

# Stage 1: 3-fold（保证每折都有 class-1 样本）
# Stage 2: 5-fold
S1_FOLDS           = 3
S2_FOLDS           = 3   # 3折保证 class-1(5个样本)每折训练集至少有3个
N_CLASSES          = 6
SEED               = 42
OPTUNA_TRIALS      = 80
S1_C0_RECALL_MIN   = 0.95
S1_C0_PENALTY      = 25.0  # Stage 1 仍保留 soft penalty，S1 只作为辅助风险特征
MINORITY_CLASSES   = [1, 2, 3, 4, 5]


def ckpt_path(name: str) -> Path:
    return CACHE_DIR / f"{CACHE_VERSION}_{name}.pkl"


def load_ckpt(name: str):
    if FORCE_REBUILD:
        return None
    path = ckpt_path(name)
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def save_ckpt(name: str, obj) -> None:
    path = ckpt_path(name)
    with open(path, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)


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
# 4. CLASS WEIGHT UTILS
# ══════════════════════════════════════════════════════
def scale_weights(base_w: np.ndarray, alpha: float) -> np.ndarray:
    """alpha=0 → 全1（无矫正），alpha=1 → 完整 balanced 权重。"""
    return 1.0 + alpha * (base_w - 1.0)


def remap_labels(ytr, yva, eff_w_full):
    """
    将折内实际出现的标签重映射为 0..K-1 的连续整数。
    返回：(ytr_r, yva_r, sw_tr_r, inv_map)
    - inv_map：连续整数 → 原始标签，用于把预测概率还原到 N_CLASSES 列。
    XGBoost 要求标签必须是从 0 开始的连续整数，LGB 折内缺类时也会崩溃。
    """
    classes = np.unique(ytr)           # 折内训练集实际有的类
    fwd = {c: i for i, c in enumerate(classes)}
    inv = {i: c for i, c in enumerate(classes)}
    ytr_r = np.array([fwd[c] for c in ytr])
    yva_r = np.array([fwd.get(c, -1) for c in yva])   # 验证集可能有训练集没有的类
    sw_r  = eff_w_full[ytr]            # 用原始标签索引权重
    return ytr_r, yva_r, sw_r, inv, fwd


def minority_weights_6class(y: np.ndarray) -> np.ndarray:
    """
    返回 6 类的权重数组，只对 class-1~5 按 1/n_c 计算并归一化，
    class-0 权重设为 0（Stage 2 优化目标完全不考虑 class-0）。
    """
    w = np.zeros(N_CLASSES)
    counts = np.array([(y == c).sum() for c in MINORITY_CLASSES], dtype=float)
    raw_w  = 1.0 / np.where(counts > 0, counts, 1.0)
    raw_w /= raw_w.sum()   # 归一化，使各类权重之和=1
    for i, c in enumerate(MINORITY_CLASSES):
        w[c] = raw_w[i]
    return w


def weighted_minority_recall(y_true: np.ndarray,
                              y_pred: np.ndarray,
                              w6: np.ndarray) -> float:
    """
    加权 minority recall：只看 class-1~5，权重 ∝ 1/n_c。
    class-0 完全不参与，允许被误判。
    """
    score = 0.0
    for c in MINORITY_CLASSES:
        if w6[c] == 0:
            continue
        n = (y_true == c).sum()
        if n == 0:
            continue
        tp = ((y_pred == c) & (y_true == c)).sum()
        score += w6[c] * (tp / n)
    return float(score)


def multiclass_class_weights(y_full: np.ndarray) -> np.ndarray:
    """
    最终 6 分类主模型的类别权重。
    对训练集中真实出现的类别计算 balanced weight，其余类保留 1.0 占位。
    """
    w = np.ones(N_CLASSES)
    present_classes = np.unique(y_full)
    w[present_classes] = compute_class_weight("balanced", classes=present_classes, y=y_full)
    return w


def classwise_recall(y_true: np.ndarray, y_pred: np.ndarray, cls: int) -> float:
    n = (y_true == cls).sum()
    if n == 0:
        return 0.0
    return float(((y_pred == cls) & (y_true == cls)).sum() / n)


def nonzero_recall(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = y_true > 0
    if not mask.any():
        return 0.0
    return float((y_pred[mask] > 0).mean())


def apply_minority_bonus(proba: np.ndarray,
                         p_nonzero: np.ndarray,
                         bonus: float,
                         gate: float) -> np.ndarray:
    """
    Only boost class-1~5 when S1 risk is high.
    No reverse penalty on class-0.
    """
    logp = np.log(np.clip(proba, 1e-12, 1.0))
    signal = np.clip((p_nonzero - gate) / max(1e-12, 1.0 - gate), 0.0, 1.0)
    logp[:, 1:] += bonus * signal[:, None]
    logp -= logp.max(axis=1, keepdims=True)
    out = np.exp(logp)
    out /= out.sum(axis=1, keepdims=True)
    return out


def pareto_frontier(candidates: list[dict]) -> list[dict]:
    frontier = []
    for i, a in enumerate(candidates):
        dominated = False
        for j, b in enumerate(candidates):
            if i == j:
                continue
            if (
                b["wmr"] >= a["wmr"] and
                b["recall_nonzero"] >= a["recall_nonzero"] and
                b["recall_c0"] >= a["recall_c0"] and
                (b["wmr"] > a["wmr"] or b["recall_nonzero"] > a["recall_nonzero"] or b["recall_c0"] > a["recall_c0"])
            ):
                dominated = True
                break
        if not dominated:
            frontier.append(a)
    frontier.sort(key=lambda x: (x["wmr"], x["recall_nonzero"], x["recall_c0"], -x["ll_weighted"]), reverse=True)
    return frontier


def search_minority_bonus(train_proba: np.ndarray,
                          test_proba: np.ndarray,
                          train_nonzero: np.ndarray,
                          test_nonzero: np.ndarray,
                          y_true: np.ndarray,
                          w6: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict, list[dict]]:
    """
    Build a frontier of operating points instead of one global best.
    Return a default point + the full frontier table.
    """
    cw6 = compute_class_weight("balanced", classes=np.arange(N_CLASSES), y=y_true)
    candidates = []
    for gate in np.linspace(0.0, 0.30, 13):
        for bonus in np.linspace(0.0, 6.0, 61):
            train_adj = apply_minority_bonus(train_proba, train_nonzero, float(bonus), float(gate))
            pred = train_adj.argmax(axis=1)
            cand = {
                "bonus": float(bonus),
                "gate": float(gate),
                "wmr": float(weighted_minority_recall(y_true, pred, w6)),
                "recall_nonzero": float(nonzero_recall(y_true, pred)),
                "recall_c0": float(classwise_recall(y_true, pred, 0)),
                "ll_weighted": float(log_loss(y_true, train_adj, sample_weight=cw6[y_true])),
                "train_proba": train_adj,
                "test_proba": apply_minority_bonus(test_proba, test_nonzero, float(bonus), float(gate)),
            }
            candidates.append(cand)

    frontier = pareto_frontier(candidates)
    if not frontier:
        raise RuntimeError("No valid operating point found")

    default = max(frontier, key=lambda x: (x["recall_nonzero"], x["wmr"], x["recall_c0"], -x["ll_weighted"]))
    summary = {
        "default_bonus": default["bonus"],
        "default_gate": default["gate"],
        "default_wmr": default["wmr"],
        "default_recall_nonzero": default["recall_nonzero"],
        "default_recall_c0": default["recall_c0"],
        "default_ll_weighted": default["ll_weighted"],
        "frontier_size": len(frontier),
    }
    return default["train_proba"], default["test_proba"], summary, frontier

def fit_lgb_or_dummy(params, Xtr, ytr, sample_weight=None, eval_set=None, callbacks=None):
    """
    LightGBM 在当前极端不平衡设置下偶发内部崩溃时，降级到 prior Dummy，
    保证 tuning / OOF 不会被单个失败 trial 打断。
    """
    model = lgb.LGBMClassifier(**params)
    fit_kwargs = {}
    if sample_weight is not None:
        fit_kwargs["sample_weight"] = sample_weight
    if eval_set is not None:
        fit_kwargs["eval_set"] = eval_set
    if callbacks is not None:
        fit_kwargs["callbacks"] = callbacks
    try:
        model.fit(Xtr, ytr, **fit_kwargs)
        return model, False
    except Exception as e:
        log.warning(f"  [S2-LGB] fit failed, fallback to DummyClassifier: {type(e).__name__}: {e}")
        dummy = DummyClassifier(strategy="prior")
        try:
            if sample_weight is not None:
                dummy.fit(Xtr, ytr, sample_weight=sample_weight)
            else:
                dummy.fit(Xtr, ytr)
        except TypeError:
            dummy.fit(Xtr, ytr)
        return dummy, True


def binary_logloss_with_penalty(y_true_bin: np.ndarray,
                                pred_nonzero: np.ndarray,
                                sample_weight: np.ndarray,
                                threshold: float = 0.5) -> tuple[float, float, float]:
    """
    Stage 1 的 soft-cascade 目标：
    - 主体是 weighted binary log-loss，训练连续风险分数 P(non-0)
    - 若 recall(class-0) 低于下界，则加软惩罚，而不是直接淘汰 trial
    """
    pred_nonzero = np.clip(pred_nonzero, 1e-6, 1 - 1e-6)
    ll = log_loss(y_true_bin, pred_nonzero, sample_weight=sample_weight, labels=[0, 1])
    pred_bin = (pred_nonzero >= threshold).astype(int)
    rec0 = recall_score(y_true_bin, pred_bin, pos_label=0)
    penalty = S1_C0_PENALTY * max(0.0, S1_C0_RECALL_MIN - rec0) ** 2
    return ll + penalty, ll, rec0


# ══════════════════════════════════════════════════════
# 6. STAGE 1 — BINARY: class-0 vs non-0
#    目标：学习连续风险分数 P(non-0)，并通过软惩罚守住 class-0 recall
# ══════════════════════════════════════════════════════


def tune_s1(X, y_orig, n_trials=OPTUNA_TRIALS):
    """
    Stage 1 调参（soft cascade）：
    - 目标：最小化 weighted binary log-loss
    - 附加：若 recall(class-0) 低于目标下界，则加软惩罚
    这让 S1 学习连续风险分数，而不是被硬阈值决定成败。
    """
    log.info(f"  [S1] Tuning binary classifier ({n_trials} trials) ...")
    y_bin = (y_orig > 0).astype(int)
    skf   = StratifiedKFold(n_splits=S1_FOLDS, shuffle=True, random_state=SEED)

    # binary balanced weight（用于 sample_weight，控制整体矫正力度）
    cw_bin = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_bin)
    log.info(f"  [S1] Binary class weights: 0->{cw_bin[0]:.2f}, 1->{cw_bin[1]:.2f}")

    def objective(trial):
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
            "min_child_samples": trial.suggest_int("min_child_samples", 1, 10),
            "subsample":         trial.suggest_float("subsample", 0.5, 1.0),
            "subsample_freq":    1,
            "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_alpha":         trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda":        trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
            "seed":              SEED,
        }
        fold_scores = []
        fold_rec0 = []
        for tr_idx, va_idx in skf.split(X, y_bin):
            Xtr, Xva     = X.iloc[tr_idx], X.iloc[va_idx]
            ytr_bin      = y_bin[tr_idx]
            yva_bin      = y_bin[va_idx]

            Xtr, Xva, _  = preprocess(Xtr.copy(), Xva.copy(), Xva.copy())

            model = lgb.LGBMClassifier(**params)
            model.fit(Xtr, ytr_bin,
                      sample_weight=eff_w[ytr_bin],
                      eval_set=[(Xva, yva_bin)],
                      callbacks=[lgb.early_stopping(50, verbose=False),
                                 lgb.log_evaluation(-1)])

            pred_nonzero = model.predict_proba(Xva)[:, 1]
            obj, _, rec0 = binary_logloss_with_penalty(
                yva_bin, pred_nonzero, eff_w[yva_bin]
            )
            fold_scores.append(obj)
            fold_rec0.append(rec0)

        trial.set_user_attr("mean_rec0", float(np.mean(fold_rec0)))
        return np.mean(fold_scores)

    study = optuna.create_study(direction="minimize",
                                sampler=TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False,
                   catch=(Exception,))

    best_val = study.best_value
    best_rec0 = study.best_trial.user_attrs.get("mean_rec0", float("nan"))
    log.info(f"  [S1] Best objective={best_val:.5f}  "
             f"alpha={study.best_params['alpha']:.3f}  mean_recall_c0={best_rec0:.4f}")
    return study.best_params, cw_bin


def train_s1_oof(X, y_orig, X_test, s1_params, cw_bin):
    """Stage 1 OOF 训练，返回每个样本的 P(non-0)。"""
    log.info("  [S1] OOF training ...")
    y_bin = (y_orig > 0).astype(int)
    skf   = StratifiedKFold(n_splits=S1_FOLDS, shuffle=True, random_state=SEED)
    alpha = s1_params["alpha"]
    eff_w = np.clip(scale_weights(cw_bin, alpha), 1e-3, None)

    params = {k: v for k, v in s1_params.items() if k != "alpha"}
    params.update({"objective": "binary", "metric": "binary_logloss",
                   "verbosity": -1, "device": "gpu", "seed": SEED})

    oof_nonzero  = np.zeros(len(y_bin))
    test_nonzero = np.zeros(len(X_test))
    fold_metrics = []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y_bin)):
        Xtr, Xva     = X.iloc[tr_idx].copy(), X.iloc[va_idx].copy()
        ytr_bin      = y_bin[tr_idx]
        yva_bin      = y_bin[va_idx]
        Xte_fold     = X_test.copy()

        Xtr, Xva, Xte_fold = preprocess(Xtr, Xva, Xte_fold)

        model = lgb.LGBMClassifier(**params)
        model.fit(Xtr, ytr_bin,
                  sample_weight=eff_w[ytr_bin],
                  eval_set=[(Xva, yva_bin)],
                  callbacks=[lgb.early_stopping(50, verbose=False),
                             lgb.log_evaluation(-1)])

        oof_nonzero[va_idx]  = model.predict_proba(Xva)[:, 1]
        test_nonzero        += model.predict_proba(Xte_fold)[:, 1] / S1_FOLDS

        pred_bin = (oof_nonzero[va_idx] >= 0.5).astype(int)
        rec0     = recall_score(yva_bin, pred_bin, pos_label=0)
        rec1     = recall_score(yva_bin, pred_bin, pos_label=1)
        fold_metrics.append((rec0, rec1))
        log.info(f"    [S1] Fold {fold+1}/{S1_FOLDS}  "
                 f"recall_c0={rec0:.4f}  recall_nonzero={rec1:.4f}")

    oof_pred_bin = (oof_nonzero >= 0.5).astype(int)
    rec0_oof = recall_score(y_bin, oof_pred_bin, pos_label=0)
    rec1_oof = recall_score(y_bin, oof_pred_bin, pos_label=1)
    log.info(f"  [S1] OOF recall_class0={rec0_oof:.4f}  recall_nonzero={rec1_oof:.4f}")

    # 每个少数类的漏检情况
    for c in MINORITY_CLASSES:
        mask = (y_orig == c)
        fn   = ((oof_pred_bin[mask] == 0)).sum()
        n    = mask.sum()
        log.info(f"    class-{c} (n={n}): missed by S1={fn}  "
                 f"recall={1 - fn/max(n,1):.3f}")

    return oof_nonzero, test_nonzero


# ══════════════════════════════════════════════════════
# 7. STAGE 2 — FINAL 6-CLASS MODEL on ALL TRAINING SAMPLES
#    使用 Stage 1 的 P(non-0) 作为辅助特征，而不是最终概率 prior
# ══════════════════════════════════════════════════════

def _s2_score(y_true: np.ndarray,
              pred_proba: np.ndarray,
              w6: np.ndarray) -> float:
    """Stage 2 优化目标：加权 minority recall。"""
    pred = pred_proba.argmax(axis=1)
    return weighted_minority_recall(y_true, pred, w6)


def tune_s2_lgb(X_s2, y_s2, w6, n_trials=OPTUNA_TRIALS):
    log.info(f"  [S2-LGB] Tuning ({n_trials} trials) ...")
    skf = StratifiedKFold(n_splits=S2_FOLDS, shuffle=True, random_state=SEED)
    cw  = multiclass_class_weights(y_s2)

    def objective(trial):
        alpha = trial.suggest_float("alpha", 0.1, 1.0)
        eff_w = scale_weights(cw, alpha)
        max_depth = trial.suggest_int("max_depth", 3, 6)
        max_num_leaves = min(31, (1 << max_depth) - 1)
        leaf_low = 2
        params = {
            "objective":              "multiclass",
            "num_class":              N_CLASSES,
            "verbosity":              -1,
            "device":                 "cpu",
            "n_estimators":           trial.suggest_int("n_estimators", 200, 800),
            "learning_rate":          trial.suggest_float("learning_rate", 0.01, 0.12, log=True),
            "num_leaves":             trial.suggest_int("num_leaves", leaf_low, max_num_leaves),
            "max_depth":              max_depth,
            "min_child_samples":      trial.suggest_int("min_child_samples", 8, 40),
            "subsample":              trial.suggest_float("subsample", 0.7, 1.0),
            "subsample_freq":         1,
            "colsample_bytree":       trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha":              trial.suggest_float("reg_alpha", 1e-2, 20.0, log=True),
            "reg_lambda":             trial.suggest_float("reg_lambda", 1e-2, 20.0, log=True),
            "seed":                   SEED,
        }
        scores = []
        for tr_i, va_i in skf.split(X_s2, y_s2):
            Xtr, Xva = X_s2.iloc[tr_i], X_s2.iloc[va_i]
            ytr, yva = y_s2[tr_i], y_s2[va_i]
            if len(np.unique(ytr)) < len(np.unique(y_s2)):
                continue
            Xtr, Xva, _ = preprocess(Xtr.copy(), Xva.copy(), Xva.copy())
            ytr_r, yva_r, sw_tr, inv_map, _ = remap_labels(ytr, yva, eff_w)
            k = len(inv_map)
            p_fold = {**params, "num_class": k}
            va_known = yva_r != -1
            eval_sets = [(Xva[va_known], yva_r[va_known])] if va_known.any() else None
            cbs = [lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)]
            model, _ = fit_lgb_or_dummy(
                p_fold, Xtr, ytr_r, sample_weight=sw_tr,
                eval_set=eval_sets,
                callbacks=cbs if eval_sets else [lgb.log_evaluation(-1)],
            )
            raw_proba = model.predict_proba(Xva)
            full_proba = np.zeros((len(yva), N_CLASSES))
            for ri, ci in inv_map.items():
                full_proba[:, ci] = raw_proba[:, ri]
            scores.append(_s2_score(yva, full_proba, w6))
        if not scores:
            return 0.0
        return np.mean(scores)

    study = optuna.create_study(direction="maximize",
                                sampler=TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False,
                   catch=(Exception,))
    log.info(f"  [S2-LGB] Best weighted_minority_recall={study.best_value:.5f}  "
             f"alpha={study.best_params['alpha']:.3f}")
    return study.best_params, cw


def tune_s2_xgb(X_s2, y_s2, w6, n_trials=OPTUNA_TRIALS):
    log.info(f"  [S2-XGB] Tuning ({n_trials} trials) ...")
    skf = StratifiedKFold(n_splits=S2_FOLDS, shuffle=True, random_state=SEED)
    cw  = multiclass_class_weights(y_s2)

    def objective(trial):
        alpha = trial.suggest_float("alpha", 0.1, 1.0)
        eff_w = scale_weights(cw, alpha)
        params = {
            "objective":        "multi:softprob",
            "num_class":        N_CLASSES,
            "eval_metric":      "mlogloss",
            "tree_method":      "hist",
            "device":           "cuda",
            "verbosity":        0,
            "random_state":     SEED,
            "n_estimators":     trial.suggest_int("n_estimators", 200, 1000),
            "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "max_depth":        trial.suggest_int("max_depth", 3, 7),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
            "subsample":        trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "gamma":            trial.suggest_float("gamma", 0, 3),
            "reg_alpha":        trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda":       trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        }
        scores = []
        for tr_i, va_i in skf.split(X_s2, y_s2):
            Xtr, Xva = X_s2.iloc[tr_i], X_s2.iloc[va_i]
            ytr, yva = y_s2[tr_i], y_s2[va_i]
            Xtr, Xva, _ = preprocess(Xtr.copy(), Xva.copy(), Xva.copy())
            ytr_r, yva_r, sw_tr, inv_map, _ = remap_labels(ytr, yva, eff_w)
            k = len(inv_map)
            p_fold = {**params, "num_class": k}
            sw_va = eff_w[yva]
            # eval_set must not contain -1 labels (classes absent from training fold)
            va_known = yva_r != -1
            eval_sets = [(Xva[va_known], yva_r[va_known])] if va_known.any() else None
            sw_eval   = [sw_va[va_known]]                  if eval_sets else None
            model = xgb.XGBClassifier(**p_fold,
                                       early_stopping_rounds=50 if eval_sets else None)
            model.fit(Xtr, ytr_r, sample_weight=sw_tr,
                      eval_set=eval_sets,
                      sample_weight_eval_set=sw_eval,
                      verbose=False)
            raw_proba = model.predict_proba(Xva)          # shape (n_va, k)
            full_proba = np.zeros((len(yva), N_CLASSES))
            for ri, ci in inv_map.items():
                full_proba[:, ci] = raw_proba[:, ri]
            scores.append(_s2_score(yva, full_proba, w6))
        return np.mean(scores)

    study = optuna.create_study(direction="maximize",
                                sampler=TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False,
                   catch=(Exception,))
    log.info(f"  [S2-XGB] Best weighted_minority_recall={study.best_value:.5f}  "
             f"alpha={study.best_params['alpha']:.3f}")
    return study.best_params, cw


def tune_s2_cat(X_s2, y_s2, w6, n_trials=OPTUNA_TRIALS):
    log.info(f"  [S2-CAT] Tuning ({n_trials} trials) ...")
    skf = StratifiedKFold(n_splits=S2_FOLDS, shuffle=True, random_state=SEED)
    cw  = multiclass_class_weights(y_s2)

    def objective(trial):
        alpha  = trial.suggest_float("alpha", 0.1, 1.0)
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
        for tr_i, va_i in skf.split(X_s2, y_s2):
            Xtr, Xva = X_s2.iloc[tr_i], X_s2.iloc[va_i]
            ytr, yva = y_s2[tr_i], y_s2[va_i]
            Xtr, Xva, _ = preprocess(Xtr.copy(), Xva.copy(), Xva.copy())
            ytr_r, yva_r, sw_tr, inv_map, _ = remap_labels(ytr, yva, eff_w)
            k = len(inv_map)
            cat_cw_fold = [float(eff_w[inv_map[ri]]) for ri in range(k)]
            p_fold = {k_: v for k_, v in params.items() if k_ != "class_weights"}
            p_fold["class_weights"] = cat_cw_fold
            va_known = yva_r != -1
            eval_pair = (Xva[va_known], yva_r[va_known]) if va_known.any() else None
            model = cb.CatBoostClassifier(**p_fold)
            model.fit(Xtr, ytr_r, eval_set=eval_pair,
                      early_stopping_rounds=50 if eval_pair else None, verbose=False)
            raw_proba = model.predict_proba(Xva)          # shape (n_va, k)
            full_proba = np.zeros((len(yva), N_CLASSES))
            for ri, ci in inv_map.items():
                full_proba[:, ci] = raw_proba[:, ri]
            scores.append(_s2_score(yva, full_proba, w6))
        return np.mean(scores)

    study = optuna.create_study(direction="maximize",
                                sampler=TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False,
                   catch=(Exception,))
    log.info(f"  [S2-CAT] Best weighted_minority_recall={study.best_value:.5f}  "
             f"alpha={study.best_params['alpha']:.3f}")
    return study.best_params, cw


# ── Stage 2 model wrappers ──
class S2LGBWrapper:
    def __init__(self, params, cw):
        alpha = params.get("alpha", 0.5)
        eff_w = scale_weights(cw, alpha)
        p = {k: v for k, v in params.items() if k not in ("alpha", "num_class")}
        p.update({"objective": "multiclass", "verbosity": -1, "device": "cpu",
                  "seed": SEED})
        self.base_params = p
        self.eff_w = eff_w
        self.inv_map = None

    def fit(self, Xtr, ytr, Xva, yva):
        ytr_r, yva_r, sw_tr, inv_map, _ = remap_labels(ytr, yva, self.eff_w)
        self.inv_map = inv_map
        k = len(inv_map)
        params = {**self.base_params, "num_class": k}
        va_known  = yva_r != -1
        eval_sets = [(Xva[va_known], yva_r[va_known])] if va_known.any() else None
        cbs = [lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)]
        self.model, _ = fit_lgb_or_dummy(
            params, Xtr, ytr_r, sample_weight=sw_tr,
            eval_set=eval_sets,
            callbacks=cbs if eval_sets else [lgb.log_evaluation(-1)],
        )

    def predict_proba(self, X):
        raw = self.model.predict_proba(X)          # (n, k)
        out = np.zeros((len(X), N_CLASSES))
        for ri, ci in self.inv_map.items():
            out[:, ci] = raw[:, ri]
        return out


class S2XGBWrapper:
    def __init__(self, params, cw):
        alpha = params.get("alpha", 0.5)
        self.eff_w = scale_weights(cw, alpha)
        p = {k: v for k, v in params.items() if k not in ("alpha", "num_class")}
        p.update({"objective": "multi:softprob", "eval_metric": "mlogloss",
                  "tree_method": "hist", "device": "cuda",
                  "verbosity": 0, "random_state": SEED})
        self.base_params = p
        self.inv_map = None

    def fit(self, Xtr, ytr, Xva, yva):
        ytr_r, yva_r, sw_tr, inv_map, _ = remap_labels(ytr, yva, self.eff_w)
        self.inv_map = inv_map
        k = len(inv_map)
        params = {**self.base_params, "num_class": k}
        va_known  = yva_r != -1
        eval_sets = [(Xva[va_known], yva_r[va_known])] if va_known.any() else None
        sw_eval   = [self.eff_w[yva][va_known]]        if eval_sets else None
        self.model = xgb.XGBClassifier(**params,
                                        early_stopping_rounds=50 if eval_sets else None)
        self.model.fit(Xtr, ytr_r, sample_weight=sw_tr,
                       eval_set=eval_sets,
                       sample_weight_eval_set=sw_eval,
                       verbose=False)

    def predict_proba(self, X):
        raw = self.model.predict_proba(X)          # (n, k)
        out = np.zeros((len(X), N_CLASSES))
        for ri, ci in self.inv_map.items():
            out[:, ci] = raw[:, ri]
        return out


class S2CATWrapper:
    def __init__(self, params, cw):
        alpha = params.get("alpha", 0.5)
        self.eff_w_full = scale_weights(cw, alpha)
        p = {k: v for k, v in params.items() if k not in ("alpha", "class_weights")}
        p.update({"loss_function": "MultiClass", "eval_metric": "MultiClass",
                  "task_type": "GPU", "verbose": False, "random_seed": SEED})
        self.base_params = p
        self.inv_map = None

    def fit(self, Xtr, ytr, Xva, yva):
        ytr_r, yva_r, _, inv_map, _ = remap_labels(ytr, yva, self.eff_w_full)
        self.inv_map = inv_map
        k = len(inv_map)
        cw_fold = [float(self.eff_w_full[inv_map[ri]]) for ri in range(k)]
        params = {**self.base_params, "class_weights": cw_fold}
        va_known  = yva_r != -1
        eval_pair = (Xva[va_known], yva_r[va_known]) if va_known.any() else None
        self.model = cb.CatBoostClassifier(**params)
        self.model.fit(Xtr, ytr_r, eval_set=eval_pair,
                       early_stopping_rounds=50 if eval_pair else None, verbose=False)

    def predict_proba(self, X):
        raw = self.model.predict_proba(X)          # (n, k)
        out = np.zeros((len(X), N_CLASSES))
        for ri, ci in self.inv_map.items():
            out[:, ci] = raw[:, ri]
        return out


def train_s2_oof(X_s2, y_s2, X_test, lgb_p, xgb_p, cat_p, cw, w6):
    """
    最终 6 分类主模型的 OOF 训练。
    输入是全量训练样本，并额外包含 Stage 1 输出的 feat_s1_nonzero 辅助特征。
    """
    log.info("  [S2] OOF training ...")
    skf      = StratifiedKFold(n_splits=S2_FOLDS, shuffle=True, random_state=SEED)
    n        = len(y_s2)
    n_test   = len(X_test)

    oof_lgb  = np.zeros((n, N_CLASSES))
    oof_xgb  = np.zeros((n, N_CLASSES))
    oof_cat  = np.zeros((n, N_CLASSES))
    test_lgb = np.zeros((n_test, N_CLASSES))
    test_xgb = np.zeros((n_test, N_CLASSES))
    test_cat = np.zeros((n_test, N_CLASSES))

    for fold, (tr_i, va_i) in enumerate(skf.split(X_s2, y_s2)):
        log.info(f"    [S2] Fold {fold+1}/{S2_FOLDS}")
        Xtr, Xva = X_s2.iloc[tr_i].copy(), X_s2.iloc[va_i].copy()
        ytr, yva = y_s2[tr_i], y_s2[va_i]
        Xte_f    = X_test.copy()

        Xtr, Xva, Xte_f = preprocess(Xtr, Xva, Xte_f)

        for wrapper_cls, p, oof_arr, test_arr in [
            (S2LGBWrapper, lgb_p, oof_lgb, test_lgb),
            (S2XGBWrapper, xgb_p, oof_xgb, test_xgb),
            (S2CATWrapper, cat_p, oof_cat, test_cat),
        ]:
            m = wrapper_cls(p, cw)
            m.fit(Xtr, ytr, Xva, yva)
            pred_va = m.predict_proba(Xva)
            oof_arr[va_i] = pred_va
            test_arr += m.predict_proba(Xte_f) / S2_FOLDS

        fold_score = _s2_score(yva, oof_xgb[va_i] * 0.5 + oof_cat[va_i] * 0.5, w6)
        log.info(f"      weighted_minority_recall(XGB+CAT avg)={fold_score:.4f}")

    # 融合权重：最大化加权 minority recall
    def neg_score(w):
        w = np.abs(w); w /= w.sum()
        blend = w[0]*oof_lgb + w[1]*oof_xgb + w[2]*oof_cat
        return -_s2_score(y_s2, blend, w6)

    res = minimize(neg_score, [1/3, 1/3, 1/3], method="SLSQP",
                   bounds=[(0, 1)]*3,
                   constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
                   options={"maxiter": 300})
    w_blend = np.abs(res.x); w_blend /= w_blend.sum()
    log.info(f"  [S2] Blend weights: LGB={w_blend[0]:.3f} "
             f"XGB={w_blend[1]:.3f} CAT={w_blend[2]:.3f}")

    oof_blend       = w_blend[0]*oof_lgb       + w_blend[1]*oof_xgb       + w_blend[2]*oof_cat
    test_blend      = w_blend[0]*test_lgb      + w_blend[1]*test_xgb      + w_blend[2]*test_cat

    score_oof = _s2_score(y_s2, oof_blend, w6)
    log.info(f"  [S2] OOF weighted_minority_recall={score_oof:.4f}")
    pred_s2 = oof_blend.argmax(axis=1)
    for c in MINORITY_CLASSES:
        n_c = (y_s2 == c).sum()
        r   = ((pred_s2 == c) & (y_s2 == c)).sum() / max(n_c, 1)
        log.info(f"    class-{c} (n={n_c}): recall={r:.3f}")
    n0 = (y_s2 == 0).sum()
    r0 = ((pred_s2 == 0) & (y_s2 == 0)).sum() / max(n0, 1)
    log.info(f"    class-0 (n={n0}, reference only): recall={r0:.3f}")
    return oof_blend, test_blend


# ══════════════════════════════════════════════════════
# 9. MAIN
# ══════════════════════════════════════════════════════
def main():
    t0 = time.time()
    log.info("->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->")
    log.info("->  EHR Pipeline -> S1-as-Feature + Full 6-Class    ->")
    log.info("->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->")

    stage = load_ckpt("stage_data")
    if stage is None:
        X, X_test, y, test_ids, sub = load_data()
        log.info("=== STAGE 2: Feature Engineering ===")
        X      = engineer_features(X)
        X_test = engineer_features(X_test)
        save_ckpt("stage_data", (X, X_test, y, test_ids, sub))
        log.info("  [Cache] saved stage_data")
    else:
        X, X_test, y, test_ids, sub = stage
        log.info("=== STAGE 2: Feature Engineering ===")
        log.info("  [Cache] loaded stage_data")

    y_bin = (y > 0).astype(int)
    log.info(f"  Binary: class-0={(y_bin==0).sum()}  non-0={(y_bin==1).sum()}")

    log.info("=== STAGE 3a: Stage-1 Tuning ===")
    log.info(f"  Soft penalty target: recall(class-0) >= {S1_C0_RECALL_MIN}")
    log.info("  Objective: weighted binary log-loss + recall(class-0) penalty")
    s1_pack = load_ckpt("stage_s1")
    if s1_pack is None:
        s1_params, cw_bin = tune_s1(X, y)
        save_ckpt("stage_s1", (s1_params, cw_bin))
        log.info("  [Cache] saved stage_s1")
    else:
        s1_params, cw_bin = s1_pack
        log.info("  [Cache] loaded stage_s1")

    log.info("=== STAGE 3b: Stage-1 OOF Training ===")
    s1_oof_pack = load_ckpt("stage_s1_oof")
    if s1_oof_pack is None:
        oof_nonzero, test_nonzero = train_s1_oof(X, y, X_test, s1_params, cw_bin)
        save_ckpt("stage_s1_oof", (oof_nonzero, test_nonzero))
        log.info("  [Cache] saved stage_s1_oof")
    else:
        oof_nonzero, test_nonzero = s1_oof_pack
        log.info("  [Cache] loaded stage_s1_oof")

    X_s2 = X.copy()
    X_test_s2 = X_test.copy()
    X_s2["feat_s1_nonzero"] = oof_nonzero
    X_test_s2["feat_s1_nonzero"] = test_nonzero
    y_s2 = y

    log.info(f"  S2 train: {len(y_s2)} samples  "
             f"(class dist: { {c: int((y_s2==c).sum()) for c in range(N_CLASSES)} })")
    log.info(f"  S2 test:  {len(X_test_s2)} samples")

    w6 = minority_weights_6class(y_s2)
    log.info("  [S2] Minority recall weights: " +
             ", ".join(f"class-{c}->{w6[c]:.4f}" for c in MINORITY_CLASSES))

    log.info("=== STAGE 4a: Stage-2 Tuning (full 6-class + feat_s1_nonzero) ===")
    s2_tune_pack = load_ckpt("stage_s2_tune")
    if s2_tune_pack is None:
        lgb_p, cw_s2 = tune_s2_lgb(X_s2, y_s2, w6)
        xgb_p, _     = tune_s2_xgb(X_s2, y_s2, w6)
        cat_p, _     = tune_s2_cat(X_s2, y_s2, w6)
        save_ckpt("stage_s2_tune", (lgb_p, cw_s2, xgb_p, cat_p))
        log.info("  [Cache] saved stage_s2_tune")
    else:
        lgb_p, cw_s2, xgb_p, cat_p = s2_tune_pack
        log.info("  [Cache] loaded stage_s2_tune")

    log.info("=== STAGE 4b: Stage-2 OOF Training ===")
    s2_oof_pack = load_ckpt("stage_s2_oof")
    if s2_oof_pack is None:
        train_final_raw, test_final_raw = train_s2_oof(
            X_s2, y_s2, X_test_s2, lgb_p, xgb_p, cat_p, cw_s2, w6)
        save_ckpt("stage_s2_oof", (train_final_raw, test_final_raw))
        log.info("  [Cache] saved stage_s2_oof")
    else:
        train_final_raw, test_final_raw = s2_oof_pack
        log.info("  [Cache] loaded stage_s2_oof")

    log.info("=== STAGE 5: Final Frontier Search ===")
    w6_full = minority_weights_6class(y)
    final_pack = load_ckpt("stage_final")
    if final_pack is None or not (isinstance(final_pack, tuple) and len(final_pack) == 4):
        if final_pack is not None:
            log.info("  [Cache] stage_final is stale; rebuilding final frontier")
        train_final, test_final, bonus_meta, frontier = search_minority_bonus(
            train_final_raw, test_final_raw, oof_nonzero, test_nonzero, y, w6_full
        )
        save_ckpt("stage_final", (train_final, test_final, bonus_meta, frontier))
        log.info("  [Cache] saved stage_final")
    else:
        train_final, test_final, bonus_meta, frontier = final_pack
        log.info("  [Cache] loaded stage_final")

    log.info(f"  [Frontier] size={bonus_meta['frontier_size']}  "
             f"default_bonus={bonus_meta['default_bonus']:.3f}  "
             f"default_gate={bonus_meta['default_gate']:.3f}  "
             f"wmr={bonus_meta['default_wmr']:.4f}  "
             f"recall_nonzero={bonus_meta['default_recall_nonzero']:.4f}  "
             f"recall_c0={bonus_meta['default_recall_c0']:.4f}  "
             f"ll_weighted={bonus_meta['default_ll_weighted']:.5f}")

    frontier_rows = []
    for row in frontier:
        frontier_rows.append({
            "bonus": row["bonus"],
            "gate": row["gate"],
            "wmr": row["wmr"],
            "recall_nonzero": row["recall_nonzero"],
            "recall_c0": row["recall_c0"],
            "ll_weighted": row["ll_weighted"],
        })

    pred_cls = train_final.argmax(axis=1)
    dist = {c: int((pred_cls == c).sum()) for c in range(N_CLASSES)}
    log.info(f"  Train argmax distribution: {dist}")

    wmr_final = weighted_minority_recall(y, pred_cls, w6_full)
    log.info(f"  Final OOF weighted_minority_recall={wmr_final:.4f}")

    for c in range(N_CLASSES):
        n = (y == c).sum()
        if n == 0: continue
        rec = ((pred_cls == c) & (y == c)).sum() / n
        flag = " -> key" if c in MINORITY_CLASSES else ""
        log.info(f"    class-{c} (n={n:5d}): recall={rec:.3f}{flag}")

    ll_unweighted = log_loss(y, train_final)
    cw6 = compute_class_weight("balanced", classes=np.arange(N_CLASSES), y=y)
    ll_weighted   = log_loss(y, train_final, sample_weight=cw6[y])
    log.info(f"  OOF log-loss: unweighted={ll_unweighted:.5f}  "
             f"weighted={ll_weighted:.5f}")

    log.info("=== STAGE 6: Generating Submissions ===")
    sub_id_col = sub.columns[0]

    def pick_frontier_point(rows, bonus: float, gate: float):
        exact = [r for r in rows if abs(r["bonus"] - bonus) < 1e-12 and abs(r["gate"] - gate) < 1e-12]
        if exact:
            return exact[0]
        return min(rows, key=lambda r: abs(r["bonus"] - bonus) + abs(r["gate"] - gate))

    presets = {
        "balanced": pick_frontier_point(frontier, 4.0, 0.05),
        "conservative": pick_frontier_point(frontier, 3.8, 0.0),
        "case_first": pick_frontier_point(frontier, 6.0, 0.0),
    }

    submission_meta = []
    for name, row in presets.items():
        result = pd.DataFrame(row["test_proba"], columns=[str(i) for i in range(N_CLASSES)])
        result.insert(0, sub_id_col, test_ids)
        prob_sums = result[[str(i) for i in range(N_CLASSES)]].sum(axis=1)
        assert (np.abs(prob_sums - 1.0) < 1e-6).all(), "Probabilities do not sum to 1!"
        out_path = OUT / f"submission_{name}.csv"
        result.to_csv(out_path, index=False)
        submission_meta.append({
            "name": name,
            "path": str(out_path),
            "bonus": row["bonus"],
            "gate": row["gate"],
            "wmr": row["wmr"],
            "recall_nonzero": row["recall_nonzero"],
            "recall_c0": row["recall_c0"],
            "ll_weighted": row["ll_weighted"],
        })
        log.info(f"  Submission[{name}] -> {out_path}  shape={result.shape}  bonus={row['bonus']:.3f} gate={row['gate']:.3f}")

    elapsed = time.time() - t0
    log.info("->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->")
    log.info(f"->  DONE in {elapsed/60:.1f} min")
    log.info(f"->  OOF weighted_minority_recall: {wmr_final:.5f}")
    log.info(f"->  OOF unweighted log-loss:      {ll_unweighted:.5f}")
    log.info("->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->->")

    metrics = {
        "wmr_final":        wmr_final,
        "ll_unweighted":    ll_unweighted,
        "ll_weighted":      ll_weighted,
        "s1_alpha":         s1_params.get("alpha"),
        "s2_lgb_alpha":     lgb_p.get("alpha"),
        "s2_xgb_alpha":     xgb_p.get("alpha"),
        "s2_cat_alpha":     cat_p.get("alpha"),
        "frontier_size":    int(bonus_meta["frontier_size"]),
        "final_bonus":      bonus_meta["default_bonus"],
        "final_bonus_gate": bonus_meta["default_gate"],
        "final_recall_c0":  bonus_meta["default_recall_c0"],
        "final_recall_non0": bonus_meta["default_recall_nonzero"],
        "s2_train_size":    int(len(y_s2)),
        "s2_class_dist":    {str(c): int((y_s2 == c).sum()) for c in range(N_CLASSES)},
        "submissions":      submission_meta,
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    pd.DataFrame(frontier_rows).to_csv(OUT / "frontier.csv", index=False)
    log.info(f"  Metrics -> {OUT}/metrics.json")
    log.info(f"  Frontier -> {OUT}/frontier.csv")



if __name__ == "__main__":
    main()
