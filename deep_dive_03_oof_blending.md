# 深度拆解 Vol.3 — OOF 训练 · Wrapper 类 · 加权融合

---

## 一、Stage 4：train_oof()（第 309–342 行）

### 1.1 为什么需要 OOF？

先看如果**不用** OOF 会出什么问题。

**错误做法 A：直接在全量训练集上训练，再在训练集上评估**
```python
model.fit(X_train, y)
pred = model.predict_proba(X_train)  # 在训练集上预测
logloss = log_loss(y, pred)          # 这个 logloss 极度乐观，严重低估真实误差
```
模型见过这些样本，天然"记住"了答案，评估完全不可信。

**错误做法 B：训练后直接在测试集预测，用测试预测值优化融合权重**
```python
test_pred_lgb = lgb_model.predict_proba(X_test)
test_pred_xgb = xgb_model.predict_proba(X_test)
# 在 test_pred 上找最优权重——测试集没有标签，无法计算 loss！
```
测试集根本没有真实标签，无从优化。

**OOF 的解决方案**：
```
训练集 18789 条，分成 5 折：

Fold1: [va:3758条] [tr:15031条]  → 在 tr 上训练 → 预测 va → 得到 OOF[0:3758]
Fold2: [tr:3758条] [va:3758条] [tr:11273条]  → 预测 va → OOF[3758:7516]
Fold3: ...
Fold4: ...
Fold5: [tr:15031条] [va:3758条]  → 预测 va → OOF[15031:18789]

拼合：OOF[0:18789] 覆盖全部训练样本，每个样本的预测来自"没见过它"的模型
→ 这是对测试集真实误差的无偏估计
→ 可以安全地在 OOF 上计算 logloss、优化融合权重
```

---

### 1.2 函数内部数据流（逐行拆解）

```python
def train_oof(model_fn, X, y, X_test, model_name):
```

参数说明：
- `model_fn`：一个**工厂函数**（lambda），每次调用返回一个新的 wrapper 实例
- `X`：完整训练特征（18789 × 183），尚未做 preprocess（每折内各自做）
- `y`：完整标签（18789,）
- `X_test`：完整测试特征（5000 × 183）
- `model_name`：只用于日志打印

```python
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
oof_preds  = np.zeros((len(y), N_CLASSES))    # (18789, 6) 全零初始化
test_preds = np.zeros((len(X_test), N_CLASSES)) # (5000, 6) 全零初始化
fold_scores = []
```

`oof_preds` 初始化为全零矩阵，每折只填入对应验证集的行，
循环结束后整个矩阵被填满——这是 OOF 的"拼图"机制。

```python
for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y)):
```

`skf.split(X, y)` 返回的是**索引对**，不是数据本身：
- `tr_idx`：shape (15031,)，训练样本的行号
- `va_idx`：shape (3758,)，验证样本的行号

**Stratified** 的含义：每折中 6 个类别的比例与全局一致。
如果不用 stratified，某折可能完全没有类别 1（全局只有 5 条），
导致模型在那折完全无法学习类别 1，评估失真。

```python
Xtr, Xva = X.iloc[tr_idx].copy(), X.iloc[va_idx].copy()
ytr, yva = y[tr_idx], y[va_idx]
Xte_fold = X_test.copy()         # 每折都重新复制测试集

Xtr, Xva, Xte_fold = preprocess(Xtr, Xva, Xte_fold)
# ↑ fit 在 Xtr 上，transform 应用到 Xva 和 Xte_fold
```

**为什么每折都单独 preprocess 测试集？**
每折的训练子集不同，因此计算出的分位数和中位数略有不同，
测试集的 transform 应该与**当前折的训练集**对齐，
而不是与上一折的参数对齐。这保证了一致性。

```python
model = model_fn()        # 调用 lambda，创建全新的 wrapper 实例
model.fit(Xtr, ytr, Xva, yva)
```

`model_fn()` 每折创建全新模型，避免折间参数污染。
调用时像这样传入：
```python
train_oof(lambda: LGBWrapper(lgb_params), X, y, X_test, "LGB")
#          ↑ 每次调用 model_fn() 都执行这个 lambda，返回新 LGBWrapper
```

```python
oof_preds[va_idx] = model.predict_proba(Xva)
# 只填写当前折的验证集行，其余行保持 0 不变（等后续折填入）
```

```python
test_preds += model.predict_proba(Xte_fold) / N_FOLDS
# 累加 5 折对测试集的预测，除以 5 取平均
# 等价于：test_preds = (pred_fold1 + pred_fold2 + ... + pred_fold5) / 5
```

**为什么测试集用 5 折平均？**
每折模型只见了 4/5 的训练数据，预测有偏差。
5 个模型各自从不同角度"看"过训练集，取均值等于用了"集成了所有训练数据视角"的模型，
预测更稳定，方差更低。

```python
fold_ll = log_loss(yva, oof_preds[va_idx])
fold_scores.append(fold_ll)
```

每折的 logloss 记录下来，最后报告均值±标准差。
如果标准差很大（如 0.15±0.08），说明模型对数据分割很敏感，可能过拟合。
如果均值±标准差较小，说明模型稳定。

```python
oof_ll = log_loss(y, oof_preds)
# 对完整 OOF（18789条）计算 logloss，比折均值更准确
```

`oof_ll` vs `np.mean(fold_scores)` 的微小差异：
- `np.mean(fold_scores)`：5 个折各自 logloss 的算术平均
- `oof_ll`：把 5 折拼在一起，统一计算一次 logloss

当各折样本数不完全相同时，两者结果略有差异。
`oof_ll` 更准确（大折贡献更大的权重），作为最终指标。

---

## 二、Wrapper 类（第 346–391 行）

### 2.1 为什么需要 Wrapper？

三个模型的 API 略有不同：

| 库 | fit 签名 | eval_set 参数名 |
|----|---------|----------------|
| LightGBM | `fit(X, y, eval_set=[(X_val, y_val)])` | eval_set |
| XGBoost | `fit(X, y, eval_set=[(X_val, y_val)])` | eval_set |
| CatBoost | `fit(X, y, eval_set=(X_val, y_val))` | eval_set（但格式是 tuple 非 list） |

`train_oof` 里统一调用 `model.fit(Xtr, ytr, Xva, yva)`，
由各 wrapper 内部转换为各自模型的实际调用格式。
这是**接口统一**（多态），让 train_oof 函数不需要知道底层是哪个模型。

### 2.2 参数合并逻辑

以 `LGBWrapper` 为例：

```python
class LGBWrapper:
    def __init__(self, params):
        p = {**params,                         # 展开 Optuna 搜到的最优参数
             "objective": "multiclass",        # 覆盖/追加固定参数
             "num_class": N_CLASSES,
             "verbosity": -1,
             "is_unbalance": True,
             "seed": SEED}
        self.model = lgb.LGBMClassifier(**p)
```

`{**params, "key": value}` 的合并规则：
- 先展开 `params` 的所有键值对
- 后面写的键会覆盖 `params` 里同名的键

这意味着 Optuna 返回的 `params` 里可能也有 `objective` 等键
（tune_lgb 的搜索空间不包含这些，但防御性合并），
固定参数会覆盖搜索参数里可能存在的冲突值。

### 2.3 XGBWrapper 的 num_class 问题

```python
class XGBWrapper:
    def __init__(self, params):
        p = {**params,
             "objective": "multi:softprob",
             "num_class": N_CLASSES,          # XGB 需要显式指定类别数
             "eval_metric": "mlogloss",
             "tree_method": "hist",
             "verbosity": 0,
             "random_state": SEED}
        self.model = xgb.XGBClassifier(**p, early_stopping_rounds=50)
```

注意 `early_stopping_rounds=50` 在构造时传入而不是在 fit 时传入。
这是 XGBoost 新版 API 的要求——旧版在 fit 里传，新版在构造时传。

### 2.4 CATWrapper 的 eval_set 格式差异

```python
def fit(self, Xtr, ytr, Xva, yva):
    self.model.fit(Xtr, ytr,
                   eval_set=(Xva, yva),         # CatBoost：tuple
                   early_stopping_rounds=50,
                   verbose=False)
```

对比 LGB/XGB：
```python
eval_set=[(Xva, yva)]   # LGB/XGB：list of tuples（支持多个验证集）
eval_set=(Xva, yva)     # CatBoost：直接 tuple（只支持一个验证集）
```

---

## 三、Stage 5：加权融合（第 397–431 行）

### 3.1 optimise_weights() 的数学细节

**优化问题的完整表述**：

```
给定：
  OOF_LGB  = (18789, 6) 矩阵，第[i,c]项 = LGB 预测样本i属于类c的概率
  OOF_XGB  = (18789, 6) 矩阵
  OOF_CAT  = (18789, 6) 矩阵
  y        = (18789,) 真实标签

求：w = [w1, w2, w3]

最小化：
  L(w) = LogLoss(y, w1·OOF_LGB + w2·OOF_XGB + w3·OOF_CAT)
       = -1/N · ΣΣ y_ic · log(w1·p_LGB_ic + w2·p_XGB_ic + w3·p_CAT_ic)

约束：
  w1 + w2 + w3 = 1   （等式约束）
  w1, w2, w3 ≥ 0     （不等式约束，通过 bounds 实现）
```

**代码实现**：
```python
def neg_logloss(w):
    w = np.abs(w)      # 防止优化器在边界附近给出负权重
    w = w / w.sum()    # 归一化（等式约束的软实现）
    blend = sum(wi * oof for wi, oof in zip(w, oof_list))
    return log_loss(y, blend)
```

这里有个细节：等式约束 `w.sum() = 1` 同时用两种方式保证：
1. **硬约束**：`constraints = {"type": "eq", "fun": lambda w: w.sum() - 1}`
2. **软约束**：函数内部 `w = w / w.sum()`（归一化）

两层保证是为了防止 SLSQP 在迭代过程中违反约束时目标函数出现 NaN。

```python
w0 = np.ones(n) / n   # 初始值：均匀权重 [1/3, 1/3, 1/3]
bounds = [(0, 1)] * n  # 每个权重在 [0, 1] 之间
result = minimize(neg_logloss, w0, method="SLSQP", ...)
```

**SLSQP 算法（Sequential Least Squares Programming）**：
- 一种处理约束优化的拟牛顿方法
- 每步用二阶泰勒展开（Hessian 近似）找下降方向
- 专门处理等式 + 不等式约束
- 比梯度下降收敛快得多（通常几十步以内）

**为什么初始值是均匀权重？**
均匀权重是合理的初始猜测（如果三模型性能相近，最优解就在附近）。
SLSQP 是局部优化，对初始值不敏感，因为这个优化问题的目标函数（logloss 的线性组合）
是凸的，局部最优即全局最优。

```python
weights = np.abs(result.x)
weights /= weights.sum()
```

最后再做一次 abs + 归一化：`result.x` 在数值上可能有极小的负值（如 -1e-10），
这是浮点精度问题，abs 修正后归一化。

### 3.2 blend() 函数

```python
def blend(preds_list, weights):
    blended = sum(w * p for w, p in zip(weights, preds_list))
    blended = blended / blended.sum(axis=1, keepdims=True)
    return blended
```

**步骤分解**：

```
Step 1: 加权求和
  blended[i, c] = w1 * OOF_LGB[i,c] + w2 * OOF_XGB[i,c] + w3 * OOF_CAT[i,c]

Step 2: 行归一化
  blended[i, :] /= sum(blended[i, :])
  确保每行（每个样本）的6个概率之和 = 1
```

**为什么加权求和后还要归一化？**
每个模型的输出已经满足每行和为 1，加权和后理论上也满足。
但浮点运算有精度误差，归一化是数值安全措施。
另外，如果某模型概率输出存在极小的负值（理论上不可能，实际极罕见），
归一化也能修正。

`keepdims=True` 的作用：
```python
blended.sum(axis=1)           # shape: (18789,)   无法直接与 (18789, 6) 广播
blended.sum(axis=1, keepdims=True)  # shape: (18789, 1)  可以广播除 (18789, 6)
```

---

## 四、融合效果的数学解释

**为什么集成会改善 logloss？**

假设两个模型 A 和 B，对某样本预测：
```
真实类别：1
模型A 预测概率：[0.1, 0.7, 0.05, 0.05, 0.05, 0.05]  → logloss贡献 = -log(0.7) = 0.357
模型B 预测概率：[0.3, 0.5, 0.05, 0.05, 0.05, 0.05]  → logloss贡献 = -log(0.5) = 0.693

均匀融合：[0.2, 0.6, 0.05, 0.05, 0.05, 0.05]  → -log(0.6) = 0.511（介于两者之间）
```

这个例子里 A 更好，均匀融合反而比 A 差。
但在**期望意义**上，当 A 和 B 的错误不相关时，融合总能降低方差：

```
Var[A+B] = Var[A] + Var[B] + 2·Cov[A,B]
```

LGB leaf-wise 和 XGB level-wise 的树结构不同，错误相关性低，
所以 Cov[A,B] 小，融合后方差下降，期望 logloss 改善。

---

## 五、本轮要点回顾

```
train_oof()
  ├─ OOF 原理：每样本由"没见过它的模型"预测，结果无偏
  ├─ StratifiedKFold：保证每折类别比例一致（处理极度不平衡）
  ├─ 测试集取5折均值：降低单折方差，等效于多模型集成
  └─ fold_ll vs oof_ll：后者更准确，是最终评估指标

Wrapper 类
  ├─ 统一接口：train_oof 不需知道底层模型类型
  ├─ 参数合并：{**optuna_params, 固定参数}，固定参数优先
  └─ API差异：CatBoost eval_set是tuple，LGB/XGB是list

optimise_weights()
  ├─ 凸优化：logloss是凸的，SLSQP局部最优=全局最优
  ├─ 两层约束：硬约束(SLSQP) + 软约束(函数内归一化)
  └─ np.abs()：修正浮点精度导致的微小负权重

blend()
  ├─ 加权求和 + 行归一化
  └─ keepdims=True：保持维度以正确广播
```

---

> **下一轮 Vol.4** 将深挖：
> - Stage 6 概率校准：为什么当前跳过，完整实现应该怎么做
> - Stage 7 提交生成：格式验证的数学意义
> - 贯穿全程的"数据泄露防控地图"：汇总所有 fit/transform 边界
> - 模型性能分析：如何读懂 metrics.json，什么范围的 logloss 算正常
