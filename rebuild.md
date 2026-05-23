# EHR 6分类项目 — 从零重建指南

> 本文档记录从项目启动到当前架构的完整思路演变，包括每一步的核心原则、踩过的坑、
> 以及如果从零开始应该直接采用的最终方案。

---

## 一、数据概况（必须牢记）

| 类别 | 含义 | 样本数 | 占比 |
|------|------|--------|------|
| 0 | 正常人 | 18,535 | 98.65% |
| 1 | 疾病A | 5 | 0.03% |
| 2 | 疾病B | 75 | 0.40% |
| 3 | 疾病C | 34 | 0.18% |
| 4 | 疾病D | 119 | 0.63% |
| 5 | 疾病E | 21 | 0.11% |

**训练集：** 18,789 样本，137 维特征  
**测试集：** 5,000 样本  
**竞赛指标：** multi-class log-loss（越低越好）

---

## 二、医学核心原则（全程不变）

> **宁可把正常人误诊为病人，也绝不能把病人漏诊为正常人。**

这条原则决定了所有设计选择：

- **FN（漏诊）代价 >> FP（误诊）代价**
- class-0（正常人）的精确率可以牺牲，但少数类（class-1~5）的召回率必须优先保证
- 数量越少的疾病类别（如 class-1，仅5例），漏诊惩罚权重越大
- **竞赛 log-loss 不是首要目标**，它在极端不平衡下是"不诚实"的指标（全预测 class-0 即可获得 ~0.093 的 log-loss）

---

## 三、历史踩坑（从零开始请直接跳过这些弯路）

### 坑1：全局 log-loss 作为优化目标

**错误做法：** Optuna 目标函数直接用 `log_loss(y_true, y_pred_proba)`  
**后果：** 模型退化，三模型 argmax 全部预测 class-0（18,789/18,789），少数类 accuracy = 0%  
**教训：** 极端不平衡下全局 log-loss 是欺骗性指标，必须用 **加权** 版本或 **召回率** 类指标

### 坑2：XGBoost 忘记传 sample_weight

**错误做法：** `XGBWrapper.fit()` 里没有传 `sample_weight`，README 说有处理但代码里没有  
**后果：** XGB 完全不知道类别不平衡的存在，等同于无权重训练  
**教训：** 三个模型（LGB/XGB/CAT）的训练和验证集都必须显式传入样本权重

### 坑3：LGB 同时传 class_weight 参数和 sample_weight

**错误做法：** `LGBMClassifier(class_weight=...)` + `fit(..., sample_weight=...)`  
**后果：** LGB 内部将两者相乘，class-1 权重变成 626²，触发 C++ 底层断言 `best_split_info.left_count > 0`，崩溃  
**教训：** LGB 只能用其中一种，**一律只传 `sample_weight`**，模型参数里不要写 `class_weight`

### 坑4：SMOTE 在极小样本上不可靠

**错误做法：** 对 class-1（5个样本）使用 SMOTE 插值到 50 个  
**后果：** 4个样本在180维空间中插值，生成的合成样本可信度极低，实测 class-1 recall 仍为 0  
**教训：** class-1 样本太少，SMOTE 无法描述该类别的真实分布。**改用 RandomOverSampler（直接复制，不插值）**，至少不引入噪声

### 坑5：XGBoost 要求标签必须是连续整数 [0..K-1]

**错误做法：** 某折训练集缺少 class-1，折内实际标签为 [0,2,3,4,5]，直接传给 `num_class=5` 的 XGBoost  
**后果：** `ValueError: Invalid classes inferred: Expected [0 1 2 3 4], got [0 2 3 4 5]`  
**教训：** 必须在每折内做标签重映射（fold-level remap）：
```python
# 折内训练集出现的类 → 连续整数
fwd = {c: i for i, c in enumerate(np.unique(ytr))}
inv = {i: c for i, c in enumerate(np.unique(ytr))}
ytr_r = [fwd[c] for c in ytr]
# predict_proba 后把 k 列结果展开回 N_CLASSES=6 列
```

### 坑6：eval_set 里包含训练集未见过的类（-1 标签）

**错误做法：** `remap_labels` 把验证集中训练集未见过的类映射成 -1，然后直接传给 `eval_set`  
**后果：** `XGBoostError: label must be in [0, num_class), found -1 in label`（eval metric 报错）  
**教训：** eval_set 必须过滤掉 -1 行：
```python
va_known = yva_r != -1
eval_sets = [(Xva[va_known], yva_r[va_known])] if va_known.any() else None
```

### 坑7：min_sum_hessian_in_leaf 不设置导致 LGB 崩溃

**错误做法：** ROS 后 class-1 有100个复制样本，配上极大的 class weight，单叶节点 hessian 总量极大，LGB 试图在极少样本叶上分裂  
**后果：** C++ 断言 `best_split_info.left_count > 0` 崩溃  
**教训：** 必须固定 `min_sum_hessian_in_leaf = max(eff_w.max() * 5, 50.0)`，防止极端权重导致异常分裂

---

## 四、最终架构：两阶段级联（Cascade v2）

### 4.1 整体流程图

```
原始训练集 (18,789 样本)
        │
        ▼
  [特征工程]  → 137维 → ~180维
  miss indicator + median impute + VarianceThreshold
        │
        ▼
╔══════════════════════════════╗
║       Stage 1: 二分类        ║
║   class-0 vs. non-0 (1~5)   ║
║  3-Fold OOF, LGB+XGB+CAT    ║
╚══════════════════════════════╝
        │
   S1 预测 non-0 的样本
   (~1,153 class-0 FP + ~50 真实 non-0)
   = 约 1,200 样本进入 Stage 2
        │
        ▼
╔══════════════════════════════╗
║       Stage 2: 6分类         ║
║   在 S1 送来的全部样本上训练  ║
║  3-Fold OOF, LGB+XGB+CAT    ║
╚══════════════════════════════╝
        │
        ▼
  融合 S1 + S2 输出
  (S1 预测为 class-0 的样本直接赋概率 [1,0,0,0,0,0])
  (S1 预测为 non-0 的样本使用 S2 的6类概率)
        │
        ▼
  最终 submission.csv
```

---

### 4.2 Stage 1：二分类

**任务：** 将所有 18,789 个样本分为「正常人（class-0）」和「疑似病例（non-0）」

#### 核心原则

| 原则 | 具体实现 |
|------|----------|
| **硬约束：class-0 召回率 ≥ 95%** | Optuna 目标函数：若 recall(class-0) < 0.95，直接返回 1e6（淘汰该 trial） |
| **软目标：最小化加权 FN 分数** | FN 权重 ∝ 1/n_c（类别越少惩罚越重），数量越少的疾病被漏诊越不可接受 |
| **class-0 完全排除在 FN 惩罚外** | 惩罚分数只对 class-1~5 计算，class-0 只参与硬约束 |

#### FN 惩罚权重（按 1/n_c 计算后归一化）

| 类别 | 样本数 | 原始权重 1/n | 归一化权重 |
|------|--------|-------------|------------|
| 1 | 5 | 0.2000 | **0.6694** |
| 2 | 75 | 0.0133 | 0.0446 |
| 3 | 34 | 0.0294 | 0.0984 |
| 4 | 119 | 0.0084 | 0.0281 |
| 5 | 21 | 0.0476 | **0.1594** |

> class-1（5例）的漏诊惩罚是 class-4（119例）的 **23.8 倍**

#### Optuna 目标函数伪代码

```python
def objective(trial):
    # 训练二分类模型（y_bin = 0 if y==0 else 1）
    ...
    # 硬约束
    rec0 = recall_score(yva_bin, pred_bin, pos_label=0)
    if rec0 < 0.95:
        return 1e6  # 淘汰
    # 软目标
    fn_score = 0
    for c in [1,2,3,4,5]:
        mask = (y_orig == c)
        fn = (pred_bin[mask] == 0).sum()   # 被预测成 class-0 的真实病例
        fn_score += fn_weight[c] * fn
    return fn_score  # 最小化
```

#### 关键实现细节

- **ROS（RandomOverSampler）：** `ROS_MIN_SAMPLES=100`，class-1 从 5 个复制到 100 个（直接复制，不插值）
- **alpha 缩放：** `eff_w = 1 + alpha * (balanced_w - 1)`，alpha 纳入 Optuna 搜索 [0.1, 1.0]
- **折数：** `S1_FOLDS=3`，保证每折训练集都有 class-1 样本
- **三模型：** LGB + XGB + CAT，各自独立调参，OOF 融合

#### Stage 1 输出

- 对每个训练样本：`s1_pred_bin`（0=正常，1=疑似病例）
- 进入 Stage 2 的样本 mask：`s2_train_mask = (s1_pred_bin == 1)`
- 预期进入 Stage 2：约 1,200 样本（~1,153 class-0 FP + ~50 真实 non-0）

---

### 4.3 Stage 2：6分类

**任务：** 对 Stage 1 送来的约 1,200 个「疑似病例」样本做完整的6类分类

**为什么只用 S1 送来的样本？** Stage 1 已经过滤掉了 ~17,500 个高置信度 class-0，Stage 2 的类别比例从 73:1 改善到约 3.6:1（class-0 vs non-0），大幅降低了学习难度。

#### 核心原则

| 原则 | 具体实现 |
|------|----------|
| **首要目标：少数类被正确分到对应疾病** | 优化指标为加权 minority recall（w ∝ 1/n_c，**只针对 class-1~5**） |
| **允许 class-0 被误判为病例** | class-0 完全排除在 Stage 2 的优化指标之外，不惩罚 FP |
| **越稀少的病例，召回权重越大** | 与 Stage 1 FN 权重逻辑一致，class-1 权重约是 class-4 的24倍 |

#### 加权 minority recall 公式

$$\text{score} = \sum_{c=1}^{5} w_c \cdot \frac{TP_c}{n_c}$$

其中 $w_c = \frac{1/n_c}{\sum_{j=1}^{5} 1/n_j}$，class-0 的 $w_0 = 0$。

#### 关键实现细节

- **折数：** `S2_FOLDS=3`，理由同 Stage 1（保证 class-1 在每折训练集中出现）
- **ROS：** 同样使用 `ROS_MIN_SAMPLES=100` 扩充 class-1
- **标签重映射（必须）：** 某折训练集可能缺少 class-1，需要 fold-level remap 保证 XGB 标签连续
- **eval_set 过滤（必须）：** 只把验证集中训练集见过的类传入 eval_set（过滤 -1）
- **min_sum_hessian_in_leaf（必须）：** `max(eff_w.max() * 5, 50.0)`，防止极端权重崩溃

#### Stage 2 输出融合

```python
# 最终概率矩阵合并规则（N_TRAIN x 6）
out = np.zeros((N_TRAIN, 6))
out[~s2_mask, 0] = 1.0          # S1 判为正常人 → 直接赋 [1,0,0,0,0,0]
out[s2_mask]     = s2_proba     # S1 判为疑似 → 使用 S2 的6类概率
out = out / out.sum(axis=1, keepdims=True)  # 归一化
```

---

## 五、特征工程（不变的基础）

执行顺序**不能颠倒**：

```
1. 生成 missing indicator（imputation 之前，否则缺失信息永久丢失）
   - 对所有缺失率 > 0 的列生成 miss_* 二值指示器（约58列）

2. 衍生临床特征（4个）
   - BMI = weight / height²
   - 脉压差 = SBP - DBP
   - MAP = DBP + 脉压差 / 3
   - 休克指数 = HR / SBP

3. SimpleImputer(strategy='median')
   - fit only on 训练折，验证/测试只 transform

4. VarianceThreshold(threshold=0.01)
   - fit only on 训练折
   - 实测：199列 → ~180列，过滤19列

5. RandomOverSampler（折内，训练集专用）
   - ROS_MIN_SAMPLES=100
   - 只对样本数 < 100 的类别执行
   - 验证集和测试集不做过采样

6. model.fit(Xtr_aug, ytr_aug, sample_weight=eff_w[ytr_aug])
```

> **严禁数据泄露：** 所有 fit 操作（分位数裁剪、Imputer、VT、ROS）均只在当前折的训练集上执行。验证集和测试集只做 transform，不参与 fit。

---

## 六、class weight 设计

### 基础权重

使用 `sklearn.utils.class_weight.compute_class_weight('balanced')`:

$$w_c = \frac{N}{K \cdot n_c}$$

### alpha 缩放（Optuna 搜索）

```python
eff_w = 1 + alpha * (balanced_w - 1)   # alpha ∈ [0.1, 1.0]
```

- `alpha=1.0`：完整 balanced weight（class-1 权重 ≈ 626）
- `alpha=0.1`：轻度矫正（class-1 权重 ≈ 63）
- 每个模型（LGB/XGB/CAT）各自独立搜索最优 alpha

### 传入方式

| 模型 | 正确做法 | 错误做法（不要做） |
|------|----------|-------------------|
| LGB | `fit(..., sample_weight=eff_w[ytr])` | `LGBMClassifier(class_weight=...)` 同时传两者 |
| XGB | `fit(..., sample_weight=eff_w[ytr], sample_weight_eval_set=[eff_w[yva]])` | 忘记传 sample_weight |
| CAT | `fit(..., )` + `CatBoostClassifier(class_weights=list(eff_w))` | `SqrtBalanced`（力度不足） |

---

## 七、模型架构与超参搜索空间

### 三模型分工

| 模型 | 特点 | 在集成中的角色 |
|------|------|---------------|
| LightGBM | leaf-wise，收敛快，对 EHR 高维稀疏友好 | 高偏差低方差基底 |
| XGBoost | level-wise，保守，方差小 | 与 LGB 互补 |
| CatBoost | 对称树，内置 class_weights | 对极端不平衡的内置支持 |

### 推荐超参搜索范围（Optuna TPE，80 trials）

```python
# LGB
"num_leaves":         [31, 127]
"max_depth":          [4, 10]
"min_child_samples":  [10, 80]
"min_sum_hessian_in_leaf": fixed = max(eff_w.max() * 5, 50.0)
"learning_rate":      [0.01, 0.2] log
"n_estimators":       [200, 1000]
"subsample":          [0.5, 1.0]
"colsample_bytree":   [0.4, 1.0]
"reg_alpha":          [1e-4, 10.0] log
"reg_lambda":         [1e-4, 10.0] log
"alpha":              [0.1, 1.0]   ← class weight 缩放因子

# XGBoost
"max_depth":          [3, 7]
"min_child_weight":   [1, 20]
"n_estimators":       [200, 1000]
"learning_rate":      [0.01, 0.2] log
"subsample":          [0.5, 1.0]
"colsample_bytree":   [0.4, 1.0]
"gamma":              [0, 3]
"reg_alpha":          [1e-4, 10.0] log
"reg_lambda":         [1e-4, 10.0] log
"alpha":              [0.1, 1.0]

# CatBoost
"depth":              [3, 7]
"iterations":         [200, 1000]
"learning_rate":      [0.01, 0.2] log
"l2_leaf_reg":        [1e-2, 10.0] log
"bagging_temperature":[0, 2]
"random_strength":    [0, 2]
"border_count":       [32, 255]
"min_data_in_leaf":   [1, 20]
"alpha":              [0.1, 1.0]
```

---

## 八、OOF 训练与评估

### 折数选择

- **S1_FOLDS = 3：** class-1 只有5个样本，3折保证每折训练集至少有3个 class-1
- **S2_FOLDS = 3：** Stage 2 中 class-1 只剩约1个真实样本（+ROS扩充），同理

### 折内跳过逻辑

对于 Stage 1 的 LGB 调参（`tune_s1_lgb`），若折内训练集缺少某类，跳过该折（`continue`），避免 LabelEncoder 崩溃。

### 标签重映射（Stage 2 必须，Stage 1 不需要）

```python
def remap_labels(ytr, yva, eff_w_full):
    classes = np.unique(ytr)
    fwd = {c: i for i, c in enumerate(classes)}
    inv = {i: c for i, c in enumerate(classes)}
    ytr_r = np.array([fwd[c] for c in ytr])
    yva_r = np.array([fwd.get(c, -1) for c in yva])  # 未见类→-1
    sw_r  = eff_w_full[ytr]
    return ytr_r, yva_r, sw_r, inv, fwd
```

### eval_set 过滤（使用 remap 后必须执行）

```python
va_known  = yva_r != -1
eval_sets = [(Xva[va_known], yva_r[va_known])] if va_known.any() else None
sw_eval   = [eff_w[yva][va_known]]              if eval_sets else None
# early_stopping_rounds 只在有 eval_set 时传入
model.fit(..., eval_set=eval_sets,
          early_stopping_rounds=50 if eval_sets else None)
```

---

## 九、融合策略

Stage 2 三模型 OOF 概率用 `scipy.optimize.minimize` 搜索融合权重（目标：最大化加权 minority recall）：

```python
def neg_score(w):
    w = np.abs(w); w /= w.sum()
    blended = w[0]*oof_lgb + w[1]*oof_xgb + w[2]*oof_cat
    return -weighted_minority_recall(y_s2, blended.argmax(axis=1), w6)

res = minimize(neg_score, x0=[1/3,1/3,1/3], method='SLSQP',
               bounds=[(0,1)]*3)
```

---

## 十、评估指标总结

| 阶段 | 优化指标 | 监控指标 |
|------|----------|----------|
| Stage 1 调参 | 加权 FN 分数（软目标）+ recall(class-0)≥0.95（硬约束） | per-class recall |
| Stage 2 调参 | 加权 minority recall（w∝1/n_c，只 class-1~5） | per-class recall |
| 最终评估 | weighted minority recall（OOF） | unweighted log-loss（竞赛指标） |

---

## 十一、代码结构（重建时的模块顺序）

```
main.py
├── 常量定义（S1_FOLDS, S2_FOLDS, ROS_MIN_SAMPLES, S1_C0_RECALL_MIN, ...）
├── load_data()
├── engineer_features()
├── preprocess(Xtr, Xva, Xte)           ← imputer + VT，fold内调用
├── apply_ros(X, y)                      ← ROS，fold内调用
├── remap_labels(ytr, yva, eff_w)        ← Stage 2 必须
├── scale_weights(cw, alpha)
├── minority_weights_6class(y)           ← w6 权重数组
├── weighted_minority_recall(y, yp, w6)
│
├── ── Stage 1 ──
├── _s1_fn_weights(y)                    ← FN 惩罚权重 1/n_c 归一化
├── _s1_weighted_fn(y_bin, pred, fn_w, y_orig)
├── tune_s1_lgb / tune_s1_xgb / tune_s1_cat
├── train_s1_oof(...)                    ← 返回 oof_nonzero_mask, test_nonzero_mask
│
├── ── Stage 2 ──
├── _s2_score(y, proba, w6)
├── tune_s2_lgb / tune_s2_xgb / tune_s2_cat
├── S2LGBWrapper / S2XGBWrapper / S2CATWrapper   ← 含 remap + eval_set 过滤
├── train_s2_oof(X_s2, y_s2, X_test_s2, ...)
│
├── ── 融合 ──
├── cascade_proba(oof_nonzero_mask, s2_full_proba, s2_train_mask)
│
└── main()
```

---

## 十二、已知局限与未来优化方向

### 局限1：class-1 本质上几乎无法学习

5个样本在180维空间中，任何算法都难以学到稳定的决策边界。ROS 复制100次可以提高梯度信号，但无法创造新的信息。**预期 class-1 recall 仍可能为 0 或很低。**

可能的出路：
- 将 class-1 并入语义最近的类别（减少类别数至5类）
- 接受 class-1 召回率为 0，把重心放在 class-2~5

### 局限2：Stage 2 中的 class-0 FP 污染

Stage 2 中约 1,153 个 class-0 样本（Stage 1 的 FP）会干扰6类分类的决策边界。虽然比例从 73:1 改善到 3.6:1，仍存在 class-0 压制少数类的风险。

### 局限3：概率校正（Platt Scaling）尚未实现

ROS 复制样本改变了训练集分布，导致模型输出的概率值被扭曲（少数类概率偏高）。Platt Scaling 可以在 OOF 预测上做后验校正，修复分布偏移。

---

*文档版本：2026-05-21*  
*对应项目状态：两阶段级联 v2 架构，XGB/CAT label remap + eval_set 过滤修复进行中*
