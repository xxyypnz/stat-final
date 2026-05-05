# 深度拆解 Vol.4 — 概率校准 · 提交生成 · 泄露防控全图 · 性能解读

---

## 一、Stage 6：概率校准（第 437–450 行）

### 1.1 当前实现

```python
def calibrate_and_evaluate(oof_blended, y):
    raw_ll = log_loss(y, oof_blended)
    log.info(f"  Blended OOF log-loss (raw):  {raw_ll:.5f}")
    log.info(f"  (Full calibration skipped to avoid OOF leakage; ...)")
    return oof_blended
```

当前只打印 logloss，没有做任何校准变换。这是正确的保守选择——原因见下。

### 1.2 为什么 GBDT 需要校准？

GBDT 输出的概率在**排序意义**上很准（AUC 高），
但在**绝对概率意义**上往往偏高或偏低（over/under-confident）。

以一个 2 分类例子说明：
```
真实阳性率：30%（即真实样本中有 30% 是正例）
GBDT 预测平均概率：0.55（系统性偏高）

→ 实际上 0.55 概率的样本里，只有 30% 是正例
→ 模型"过度自信"，logloss 惩罚过高置信的错误预测
```

可视化表现为校准曲线（Reliability Diagram）偏离对角线。

### 1.3 为什么这里跳过校准？

**陷阱：在 OOF 上 fit 校准器会造成轻微泄露。**

正确的校准流程需要一个**独立的校准集**：
```
完整数据
  ├─ 训练集（80%）：训练基础模型
  ├─ 校准集（10%）：用训练好的模型预测，fit 校准器参数
  └─ 测试集（10%）：最终评估
```

在我们的设置里，OOF 预测已经用尽了全部训练数据——
没有额外的"校准集"可用。如果在 OOF 上 fit 校准器，
实际上是在用模型见过的数据来调整输出，违反了无偏原则。

**结论**：对于 logloss 竞赛，如果三个模型已经经过 Optuna 优化，
融合后概率通常已经相当准确，跳过校准损失很小（0.001–0.003 logloss）。

### 1.4 如果要实现完整校准（扩展知识）

**方法一：温度缩放（Temperature Scaling）**
```python
# 对 logits（softmax 前的值）除以温度 T
# T > 1 → 软化概率（降低置信度）
# T < 1 → 硬化概率（提高置信度）
# 只有 1 个参数，过拟合风险低

def temperature_scale(logits, T):
    return softmax(logits / T)
```

**方法二：Isotonic Regression（等渗回归）**
```python
from sklearn.isotonic import IsotonicRegression
# 保序约束：校准后排序与校准前相同
# 参数多，需要足够的校准集样本（>1000 per class）
```

**方法三：Platt Scaling（普拉特缩放）**
```python
from sklearn.linear_model import LogisticRegression
# 在 OOF 概率上训练一个 Logistic Regression
# 参数少（2个：截距+系数），适合小样本校准集
```

对于本题（严重不平衡，少数类样本极少），
任何校准方法都面临少数类样本不足的困难，
当前跳过校准是合理的工程决策。

---

## 二、Stage 7：提交生成（第 509–541 行）

### 2.1 格式构建

```python
sub_id_col = sub.columns[0]
# sub.columns[0] 是乱码（\ufffd\ufffd\ufffd），但字符串本身没问题
# 用它作为结果 DataFrame 的第一列名，保证与 sample_submission 格式完全一致

result = pd.DataFrame(test_blend, columns=[str(i) for i in range(N_CLASSES)])
# test_blend shape: (5000, 6)
# columns: ["0", "1", "2", "3", "4", "5"]

result.insert(0, sub_id_col, test_ids)
# 在第0列位置插入 ID 列
# result shape: (5000, 7)，第0列是ID，第1-6列是概率
```

最终格式（匹配 sample_submission_2.csv）：
```
ID    0       1       2       3       4       5
16246 0.9876  0.0002  0.0041  0.0018  0.0053  0.0010
16252 0.8913  0.0005  0.0312  0.0215  0.0441  0.0114
...
```

### 2.2 概率和校验

```python
prob_sums = result[[str(i) for i in range(N_CLASSES)]].sum(axis=1)
assert (np.abs(prob_sums - 1.0) < 1e-6).all(), "Probabilities do not sum to 1!"
```

这个 assert 是**运行时安全网**。
正常情况下 `blend()` 已经做了归一化，这里应该总是通过。
但如果将来代码被修改（去掉归一化），这行会及时发现问题而不是悄悄提交错误结果。

`1e-6` 的容差：浮点数计算不能要求精确等于 1.0，
`0.9999999` 和 `1.0000001` 都是可接受的。

---

## 三、贯穿全程的数据泄露防控地图

这是整个 pipeline 里所有 `.fit()` 操作的汇总，是理解"哪里可能泄露"的核心。

```
┌─────────────────────────────────────────────────────────────────────┐
│                    数据流与 fit/transform 边界                       │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  全量数据 X (18789×183)                                             │
│       │                                                             │
│       ▼                                                             │
│  engineer_features()   ← 无 fit，纯计算（无泄露风险）               │
│       │                                                             │
│       ▼                                                             │
│  ┌────────────────────────────────────────┐                        │
│  │  Optuna tune (3折内层CV)               │                        │
│  │  ┌──────────────────────────────────┐  │                        │
│  │  │  每折 preprocess(Xtr, Xva, _)    │  │                        │
│  │  │  ├─ quantile(0.01, 0.99) FIT Xtr │  │  ← 只看Xtr            │
│  │  │  ├─ clip TRANSFORM Xva           │  │                        │
│  │  │  ├─ SimpleImputer FIT Xtr        │  │  ← 只看Xtr            │
│  │  │  └─ imputer TRANSFORM Xva        │  │                        │
│  │  │                                  │  │                        │
│  │  │  lgb/xgb/cat.fit(Xtr, ytr)       │  │  ← 只看Xtr + ytr      │
│  │  │  .predict_proba(Xva) → score     │  │                        │
│  │  └──────────────────────────────────┘  │                        │
│  └────────────────────────────────────────┘                        │
│       │                                                             │
│       ▼                                                             │
│  ┌────────────────────────────────────────────────────────────┐    │
│  │  train_oof (5折外层CV)                                      │    │
│  │  ┌──────────────────────────────────────────────────────┐  │    │
│  │  │  每折 preprocess(Xtr, Xva, Xte)                      │  │    │
│  │  │  ├─ quantile FIT Xtr（再次，因为折划分不同）           │  │    │
│  │  │  ├─ clip TRANSFORM Xva ✓  Xte ✓                     │  │    │
│  │  │  ├─ SimpleImputer FIT Xtr                            │  │    │
│  │  │  └─ imputer TRANSFORM Xva ✓  Xte ✓                  │  │    │
│  │  │                                                      │  │    │
│  │  │  model.fit(Xtr, ytr, eval_set=[(Xva, yva)])          │  │    │
│  │  │  oof_preds[va_idx] = predict_proba(Xva)              │  │    │
│  │  │  test_preds += predict_proba(Xte) / N_FOLDS          │  │    │
│  │  └──────────────────────────────────────────────────────┘  │    │
│  └────────────────────────────────────────────────────────────┘    │
│       │                                                             │
│       ▼                                                             │
│  optimise_weights(oof_preds, y)   ← 只用训练集OOF（无泄露）        │
│       │                                                             │
│       ▼                                                             │
│  blend(test_preds, weights)       ← test_preds来自上面的5折均值    │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

**三个关键防线**：

| 防线 | 位置 | 保护的是 |
|------|------|---------|
| quantile 只在 Xtr 上 fit | preprocess() | 防止测试集分布影响 clip 边界 |
| imputer 只在 Xtr 上 fit | preprocess() | 防止测试集均值影响训练集填充 |
| OOF 验证只用"未见过"的模型 | train_oof() | 防止评估指标虚假乐观 |

---

## 四、如何读懂运行结果

### 4.1 典型的 metrics.json 输出解读

```json
{
  "ll_lgb":    0.082,
  "ll_xgb":    0.091,
  "ll_cat":    0.078,
  "ll_blend":  0.074,
  "weights_lgb": 0.31,
  "weights_xgb": 0.25,
  "weights_cat": 0.44
}
```

**解读**：
- CatBoost 最强（0.078），权重最高（44%）
- 融合后（0.074）比最优单模型（0.078）又低了 0.004
- 0.004 的提升看似小，但 logloss 是对数尺度，实际上相当于概率估计改善了约 0.4%

**什么范围的 logloss 算正常？**

| logloss 范围 | 含义 |
|-------------|------|
| > 0.5 | 模型基本无效，接近随机猜测 |
| 0.2 – 0.5 | 模型有一定效果，但还有大量提升空间 |
| 0.05 – 0.2 | 合理水平，取决于任务难度 |
| < 0.05 | 在高度不平衡任务中常见（大部分样本是类0，预测很准） |

本题极度不平衡（98.6% 是类0），即使全部预测为类0：
```
logloss = -[18535/18789 × log(1) + 254/18789 × log(tiny)] 
        ≈ 几个较大的惩罚项
```
真正有意义的是模型能不能给少数类（类1–5）一个合理的概率。

### 4.2 如何判断折间稳定性

训练日志中每折都会输出：
```
[LGB] Fold 1/5   logloss=0.081
[LGB] Fold 2/5   logloss=0.079
[LGB] Fold 3/5   logloss=0.084
[LGB] Fold 4/5   logloss=0.082
[LGB] Fold 5/5   logloss=0.083
[LGB] OOF log-loss: 0.082 (folds: 0.082 ± 0.002)
```

**std < 0.005**：折间非常稳定，模型泛化好。
**std > 0.02**：折间差异大，可能存在：
- 少数类在某折分布集中（Stratified 已缓解但不能完全消除）
- 模型对数据分割过于敏感（考虑增加正则化）

### 4.3 权重分布的诊断意义

| 权重分布 | 含义 |
|---------|------|
| 接近均匀 [0.33, 0.33, 0.33] | 三模型性能相近，融合主要降低方差 |
| 一个接近1 [0.90, 0.05, 0.05] | 某模型显著更强，其他模型几乎没贡献（考虑去掉弱模型） |
| 某权重为0 [0.55, 0.45, 0.00] | 某模型的预测方向与其他两个高度共线，净贡献为零 |

---

## 五、整个 main.py 的思维导图（总结）

```
main.py
│
├─ 全局配置（N_FOLDS, SEED, OPTUNA_TRIALS）
│    └─ 集中管理，改一处全局生效
│
├─ load_data()
│    ├─ 处理 GBK/UTF-8 编码问题（乱码列名）
│    ├─ 分离 ID / 特征 / 标签（防 ID 进入模型）
│    └─ 列对齐（防训练测试特征不一致）
│
├─ engineer_features()  [全量执行，无泄露]
│    ├─ 位置索引取列（应对乱码）
│    ├─ 4个临床衍生特征（给树模型更好的分裂候选）
│    └─ 缺失值指示器（把"是否缺失"编码为信号）
│
├─ tune_lgb/xgb/cat()  [Optuna, 3折内层CV]
│    ├─ TPE 贝叶斯优化（比网格搜索高效10–100倍）
│    ├─ 每个 trial 都在 Fold 内 preprocess（防泄露）
│    ├─ early_stopping（n_estimators是上限，实际提前停）
│    └─ 返回 best_params 字典
│
├─ train_oof()  [5折外层CV]
│    ├─ Stratified KFold（保证少数类在每折中存在）
│    ├─ 每折内 preprocess（fit只在Xtr，防泄露）
│    ├─ model_fn()：每折创建新实例（防参数污染）
│    ├─ oof_preds：拼图机制，覆盖全量训练集
│    └─ test_preds：5折均值（降低预测方差）
│
├─ optimise_weights()
│    ├─ SLSQP 凸优化（全局最优，不陷入局部）
│    └─ 两层约束保证权重合法
│
├─ blend()
│    └─ 加权求和 + 行归一化（数值安全）
│
├─ calibrate_and_evaluate()
│    └─ 当前仅评估，不校准（无独立校准集，跳过是正确选择）
│
└─ 提交生成
     ├─ 格式严格匹配 sample_submission_2.csv
     └─ assert 概率和为1（运行时安全网）
```

---

## 六、如果你想进一步提升分数

按预期收益排序：

| 改动 | 预期 logloss 改善 | 成本 |
|------|-----------------|------|
| `OPTUNA_TRIALS = 80` | 0.002–0.005 | 时间翻倍 |
| `use_iterative=True`（IterativeImputer） | 0.001–0.003 | 时间增加 3–5× |
| `N_FOLDS = 10` | 0.001–0.002 | 时间翻倍 |
| 增加 GBDT 第四个模型（如 HistGradientBoosting） | 0.001–0.003 | 代码量适中 |
| SMOTE 过采样少数类（需在 fold 内） | 不确定，有时反效果 | 中等 |
| 二层 Stacking（用 OOF 作为新特征训练元学习器） | 0.002–0.008 | 代码量较大 |

---

> 至此四轮深度拆解已覆盖 main.py 的全部模块。
> 如需继续，可以做 Vol.5：动手实验篇——
> 如何在不改动 main.py 架构的情况下做对照实验（如关闭某个模型、对比有无特征工程）。
