# 深度拆解 Vol.2 — 预处理 · Optuna 超参调优

---

## 一、Stage 3a：preprocess()（第 152–181 行）

`preprocess()` 在**每个 Fold 内部**被调用，是整个流水线里数据泄露防控最核心的函数。

### 1.1 函数签名与调用时机

```python
def preprocess(X_tr, X_va, X_te, use_iterative=False):
    ...
    return X_tr, X_va, X_te
```

调用位置有两处：

| 调用位置 | X_tr | X_va | X_te |
|---------|------|------|------|
| Optuna tune 内（调参阶段） | 当前折训练集 | 当前折验证集 | **验证集再传一遍**（占位用，结果丢弃） |
| train_oof 内（正式训练） | 当前折训练集 | 当前折验证集 | 完整测试集 |

Optuna 里传 `Xva` 两次的写法：
```python
Xtr, Xva, _ = preprocess(Xtr.copy(), Xva.copy(), Xva.copy())
#                                                  ↑ 占位，只是为了函数签名统一
#                                      _ 表示返回值不用
```
调参阶段不需要生成测试集预测，所以测试集位置随便传什么都行，
但函数要求三个参数，所以传 Xva 的副本凑数。

---

### 1.2 分位数 Clip（第 160–167 行）

```python
numeric_cols = X_tr.select_dtypes(include=[np.number]).columns
clip_cols = [c for c in numeric_cols
             if X_tr[c].nunique() > 10          # 排除二元/低基数列
             and "feat_missing" not in c]        # 排除缺失指示器（只有0/1）

lower = X_tr[clip_cols].quantile(0.01)   # 仅在训练折上计算
upper = X_tr[clip_cols].quantile(0.99)

X_tr[clip_cols] = X_tr[clip_cols].clip(lower=lower, upper=upper, axis=1)
X_va[clip_cols] = X_va[clip_cols].clip(lower=lower, upper=upper, axis=1)
X_te[clip_cols] = X_te[clip_cols].clip(lower=lower, upper=upper, axis=1)
```

**为什么要 clip？**

EHR 数据中极端值很常见（如血糖 0.1 或 9999，因仪器故障或手工录入错误）。
GBDT 对异常值有一定鲁棒性（分裂点不会受单个极值影响太大），
但如果测试集出现训练集从未见过的极端值，仍可能导致叶节点权重偏移。
Clip 是一道廉价的保险。

**为什么只 clip `nunique() > 10` 的列？**

`nunique() <= 10` 的列通常是类别编码（如 0/1/2 表示"否/是/未知"），
clip 到 1% 和 99% 可能直接把有效类别值截掉。比如一列只有 {0, 1, 2}，
99th percentile 可能是 1，那 `2` 就被错误截为 `1`。

**数据泄露防控**：
`lower` 和 `upper` 只从 `X_tr`（当前折的训练子集）计算。
`X_va` 和 `X_te` 只做 transform，不重新计算分位数。

这意味着验证集里偶尔可能有超出 `[lower, upper]` 范围的值——这是**故意的**，
它代表真实世界中"训练时没见过的极端情况"，clip 只是把它拉到训练时见过的范围边界。

---

### 1.3 两种填充方式对比（第 172–179 行）

```python
if use_iterative:
    imputer = IterativeImputer(max_iter=10, random_state=SEED, skip_complete=True)
else:
    imputer = SimpleImputer(strategy="median")

X_tr = pd.DataFrame(imputer.fit_transform(X_tr), columns=X_tr.columns)
X_va = pd.DataFrame(imputer.transform(X_va),     columns=X_va.columns)
X_te = pd.DataFrame(imputer.transform(X_te),     columns=X_te.columns)
```

| 对比维度 | SimpleImputer (median) | IterativeImputer |
|---------|----------------------|-----------------|
| **原理** | 每列独立，用该列训练折中位数填充 | 把每个缺失特征建模为其他特征的线性函数，迭代求解 |
| **速度** | 极快（O(n·p)） | 慢（O(n·p²·max_iter)） |
| **效果** | 忽略特征间相关性 | 利用特征间相关性，EHR 中效果更好 |
| **风险** | 低，稳定 | 迭代不收敛时结果不稳定 |
| **当前默认** | ✓ (use_iterative=False) | 可改为 True 提升精度 |

**IterativeImputer 的工作流程**：
```
初始：所有缺失位置用中位数粗填充
第1轮：
  对特征 A（有缺失）：用其他所有特征建回归模型，预测 A 的缺失值
  对特征 B（有缺失）：用其他所有特征建回归模型，预测 B 的缺失值
  ...（对每个有缺失的特征都做一遍）
第2轮：用第1轮填好的值重新建模，再次预测缺失值
...（重复 max_iter=10 次）
```

在 EHR 中，例如 CK-MB 和 TnI 高度相关（都是心肌损伤标志物），
IterativeImputer 能用 CK-MB 的值推断 TnI 的缺失值，
而 SimpleImputer 只会填中位数，丢失了这个信息。

**`.fit_transform()` vs `.transform()` 的区别**：
- `.fit_transform(X_tr)`：先学习 X_tr 的统计参数（各列中位数，或回归系数），再填充
- `.transform(X_va/X_te)`：直接用已学到的参数填充，不重新学习

如果对 X_va 调用 `.fit_transform()`，就会用验证集自己的中位数填充，
相当于让验证集"自我修复"——这是数据泄露。

---

## 二、Stage 3b：Optuna 超参调优（第 187–303 行）

### 2.1 Optuna 的工作机制

```
创建 Study（优化任务）
    │
    ├─ Trial 1：TPE Sampler 随机选一组参数（冷启动阶段）
    │    └─ 在 3 折内训练 → 评估 mean logloss → 记录结果
    │
    ├─ Trial 2：随机选（冷启动通常持续约 n_startup_trials=10 次）
    │    └─ 同上
    │
    ├─ Trial 11：TPE 开始建代理模型
    │    ├─ 用前10次的（参数, logloss）对拟合两个 Parzen 估计器：
    │    │    l(x)：好结果对应的参数分布（logloss 低的 top 25%）
    │    │    g(x)：差结果对应的参数分布
    │    └─ 采样使 l(x)/g(x) 最大的参数点
    │
    ├─ Trial 12–40：不断更新代理模型，智能采样
    │
    └─ 返回 study.best_params（40次中 logloss 最低的参数组合）
```

**为什么调参用 3 折而不是 5 折？**
调参只是找参数方向，不需要最精确的估计。
3 折比 5 折快 40%，40 次 trial × 3 折 × 3 模型 = 360 次训练；
如果用 5 折就是 600 次。在保证方向正确的前提下节省时间。

**为什么正式训练用 5 折？**
最终 OOF 预测需要尽量准确，且 5 折比 3 折的验证集更多，
OOF 概率估计更稳定，融合权重优化更可靠。

---

### 2.2 LightGBM 的超参（第 192–210 行）

```python
params = {
    # ── 固定参数（不搜索）──
    "objective":     "multiclass",    # 多分类任务
    "num_class":     6,               # 类别数
    "metric":        "multi_logloss", # 评估指标
    "verbosity":     -1,              # 关闭所有输出
    "boosting_type": "gbdt",          # 标准梯度提升（vs dart/goss）
    "is_unbalance":  True,            # 自动上采样少数类
    "seed":          SEED,

    # ── 搜索参数 ──
    "n_estimators":      trial.suggest_int("n_estimators", 300, 1200),
    "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
    "num_leaves":        trial.suggest_int("num_leaves", 20, 150),
    "max_depth":         trial.suggest_int("max_depth", 3, 10),
    "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
    "subsample":         trial.suggest_float("subsample", 0.6, 1.0),
    "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.5, 1.0),
    "reg_alpha":         trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
    "reg_lambda":        trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
}
```

逐参解释：

| 参数 | 含义 | 搜索范围设计依据 |
|------|------|---------------|
| `n_estimators` | 最大树的棵数（迭代轮数） | 300–1200：配合 early_stopping，实际提前停止，上限是安全边界 |
| `learning_rate` | 每棵树对最终预测的贡献缩放比例（步长） | 0.01–0.15 log 均匀：小学习率需要更多树但泛化更好；log 采样确保小值区域被充分探索 |
| `num_leaves` | 每棵树最多叶子数（控制树的复杂度） | 20–150：LGB 用 leaf-wise 生长，叶子数直接决定模型容量 |
| `max_depth` | 树的最大深度（另一个复杂度控制） | 3–10：与 num_leaves 共同限制过拟合 |
| `min_child_samples` | 一个叶子节点至少需要多少样本才能分裂 | 5–50：在严重不平衡场景下非常关键，太小会对少数类过拟合 |
| `subsample` | 每棵树随机抽取的行比例（行采样） | 0.6–1.0：引入随机性，降低方差 |
| `colsample_bytree` | 每棵树随机抽取的列比例（列采样） | 0.5–1.0：类似随机森林，减少特征间共线性影响 |
| `reg_alpha` | L1 正则化系数 | 1e-4–10 log：L1 产生稀疏解，让不重要特征权重归零 |
| `reg_lambda` | L2 正则化系数 | 1e-4–10 log：L2 平滑所有权重，防止单个特征主导 |

**`log=True` 的采样含义**：
```
log=False（线性采样）：0.01, 0.028, 0.046, 0.064, ...（等差）
log=True （对数采样）：0.01, 0.018, 0.032, 0.056, 0.10, ...（等比）
```
对于学习率、正则化这类参数，0.001→0.01 的差距（10倍）远比 0.1→0.109 的差距更有意义，
所以用对数采样让小值区域得到更密集的探索。

**`is_unbalance=True` 的效果**：
LGB 自动计算各类别的样本权重：
```
weight(class c) = total_samples / (n_classes × count(class c))
weight(class 0) = 18789 / (6 × 18535) ≈ 0.169   （降权多数类）
weight(class 1) = 18789 / (6 × 5)     ≈ 626.3    （重权最小类）
```
这让模型在梯度计算时对少数类样本的损失给予更大惩罚。

---

### 2.3 early_stopping 与 n_estimators 的关系

```python
model.fit(Xtr, ytr, eval_set=[(Xva, yva)],
          callbacks=[lgb.early_stopping(50, verbose=False),
                     lgb.log_evaluation(-1)])
```

`early_stopping(50)` 的含义：
```
轮次  验证集logloss
1     0.450
10    0.320
50    0.180
100   0.142
150   0.138
200   0.137   ← 最优点
201   0.1371
250   0.1372
...
250   0.1375   ← 250 = 200 + 50，触发 early stopping
```
当验证集 logloss 连续 50 轮没有改善，训练停止，使用第 200 轮的模型。

**这解释了为什么 `n_estimators` 可以搜到 1200**：
1200 是上限，实际训练往往在 200–600 轮就 early stop，
所以 n_estimators 越大不等于越慢——它只是"允许最多训练这么多轮"。

---

### 2.4 XGBoost 特有参数（第 235–250 行）

对比 LGB，XGB 独有的几个参数：

| 参数 | 含义 | 与LGB对应关系 |
|------|------|-------------|
| `min_child_weight` | 一个叶子的最小样本权重之和 | 类似 `min_child_samples`，但以权重计算 |
| `gamma` | 节点分裂所需的最小损失减少量 | LGB 没有直接对应，是额外的剪枝参数 |
| `tree_method="hist"` | 使用直方图算法（近似分裂） | LGB 默认也是 hist，效果相近但实现不同 |
| `objective="multi:softprob"` | 输出每个类别的概率（softmax） | LGB 的 `multiclass` 也输出概率 |

**`gamma` 参数详解**：
```
分裂前叶子的损失：L_parent
分裂后两子叶子损失之和：L_left + L_right

只有当 (L_parent - L_left - L_right) > gamma 时，才真正分裂
```
gamma 越大，分裂条件越严格，树越简单（更保守）。
在不平衡数据中，gamma 可以防止为少数类过度生长树枝。

---

### 2.5 CatBoost 特有参数（第 274–287 行）

| 参数 | 含义 | 注意点 |
|------|------|--------|
| `iterations` | 树的棵数（对应 n_estimators） | CatBoost 用 `iterations` 而非 `n_estimators` |
| `depth` | 树的深度 | CatBoost 默认对称树，depth=6 比 LGB num_leaves=64 简单得多 |
| `l2_leaf_reg` | L2 正则化（对应 reg_lambda） | 范围 0.01–20，对称树结构使正则化更敏感 |
| `bagging_temperature` | 控制 Bayesian Bootstrap 强度 | 0=无随机性，1=标准，2=更强随机性 |
| `random_strength` | 分裂时的随机性强度 | 防止过拟合，类似 subsample 的效果 |
| `border_count` | 每个特征的分裂候选点数量 | 32–255，越大越精细但越慢（类似 XGB 的 max_bin） |
| `auto_class_weights="Balanced"` | 自动按频率倒数加权 | 比 LGB 的 is_unbalance 更直观 |

**CatBoost 对称树的本质**：
```
普通树（LGB/XGB）：
          [Feature A < 5?]
         /               \
  [Feat B < 2?]     [Feat C < 8?]    ← 左右子树用不同特征分裂
  /          \     /          \

对称树（CatBoost）：
          [Feature A < 5?]
         /               \
  [Feature A < 3?]  [Feature A < 7?]  ← 同层用相同特征和不同阈值
```
对称树每层只有一个分裂特征，整棵树可以用一个特征值的向量表示，
推理时极快（O(depth) 而不是 O(2^depth)），且天然防止过拟合。

---

## 三、本轮要点回顾

```
preprocess()
  ├─ clip（分位数只从X_tr算）→ 防泄露 + 处理极端值
  ├─ SimpleImputer（默认）   → 快速，每列独立中位数填充
  └─ IterativeImputer（可选）→ 慢但准确，捕捉特征间相关性

Optuna 调参
  ├─ 3折快速验证（方向正确即可，不需最精确）
  ├─ TPE Sampler：10次随机探索 + 后续贝叶斯优化
  ├─ log=True 采样：对小值区域密集探索
  ├─ early_stopping(50)：n_estimators是上限，实际提前停止
  └─ 三模型各自独立搜索，参数空间和含义各有差异
```

---

> **下一轮 Vol.3** 将深挖：
> - `train_oof()`：OOF 机制的完整数学逻辑，fold 内数据流动细节
> - `LGBWrapper / XGBWrapper / CATWrapper`：为什么需要 wrapper 类，调参参数与训练参数如何合并
> - `optimise_weights()`：SLSQP 算法原理，`neg_logloss` 函数的数学细节
> - `blend()`：加权平均 + 归一化的必要性
