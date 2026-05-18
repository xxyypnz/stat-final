# CLAUDE_STAGE_0518.md
# EHR 6分类项目 — 阶段性技术总结

---

## 一、项目背景

电子病历（EHR）6分类任务。训练集 18,789 个样本，137维特征，测试集 5,000 个样本。
评估指标：multi-class log-loss（越小越好）。

**核心挑战：极端类别不平衡。**

| 类别 | 样本数 | 占比 |
|------|--------|------|
| 0 | 18,535 | 98.65% |
| 1 | 5 | 0.03% |
| 2 | 75 | 0.40% |
| 3 | 34 | 0.18% |
| 4 | 119 | 0.63% |
| 5 | 21 | 0.11% |

---

## 二、阶段回顾

### 阶段 0：初始版本（基线）

**做了什么：**
构建了完整的竞赛级 pipeline 骨架：LightGBM + XGBoost + CatBoost 三模型，Optuna 超参搜索（80 trials），Stratified 5-Fold OOF 训练，scipy.optimize 加权融合，SimpleImputer median 填充，缺失率 >30% 的列生成 missing indicator，4个衍生临床特征（BMI、脉压差、MAP、休克指数）。

**结果：**
- OOF log-loss：0.08017（虚假）
- 三个模型 argmax 全部预测为 class-0，18789/18789

**暴露的问题：**
整体 log-loss 看起来良好，实际上模型完全退化——少数类 log-loss 高达 5.18，模型学到的是"全预测 class-0"这个退化解。

---

### 阶段 1：问题诊断

**发现的根本原因（按严重程度）：**

1. **XGBoost 完全没有不平衡处理**（代码 bug）：`XGBWrapper` 未传入任何 `class_weight` 或 `sample_weight`，README 声称有处理但实现里根本没有。

2. **Optuna 调参在优化退化解**：目标函数是全局 `log_loss`，在98.65% class-0 的情况下"全预测 class-0"已能达到约 0.093，TPE sampler 的搜索方向天然强化退化。

3. **LightGBM `is_unbalance=True` 力度不足**：对多分类支持有限，class-1 只有5个样本，梯度信号被多数类完全压倒。

4. **CatBoost 用 `SqrtBalanced` 而非 `Balanced`**：权重 ∝ 1/√freq，矫正力度只有 Balanced 的一半。

5. **Early stopping 提前终止**：模型前几十轮靠"全预测 class-0"就触发 early stopping，少数类信号没有机会被学习。

**核心洞察：** log-loss 在极端不平衡下是"不诚实"的目标函数，预测全为 class-0 即可获得 ~0.093 的全局 loss，优化器没有动力去学习少数类。

---

### 阶段 2：特征工程与预处理重构

**缺失值分析结论：**
- 137列中58列有缺失，其中38列缺失率 >50%，最高达92%
- 简单用 SimpleImputer(median) 对高缺失列填充后，该列超过一半的值都是同一个数，方差趋近于零，对树模型毫无分裂价值

**修改一：missing indicator 策略**

原代码：只对缺失率 >30% 的列生成指示器（42个）
修改后：对所有缺失率 >0 的原始列全部生成 `miss_*` 指示器（58个）

理由：无法用边际缺失率差异可靠判断哪列指示器有判别力（少数类样本量太少，估计不稳定）。全部保留，依赖后续 VarianceThreshold 自动淘汰。**必须在 imputation 之前生成**，否则缺失信息永久丢失。

**修改二：VarianceThreshold 加入 preprocess()**

在 median 填充之后，统一执行 `VarianceThreshold(threshold=0.01)`，过滤近零方差列。
- fit only on 训练折，验证集/测试集只做 transform，防止数据泄露
- 实测：199列 → 180列，过滤掉19列（10个原始特征 + 9个 miss 指示器）
- 被过滤的10个原始特征：9个是缺失率<1%但 dominant 值 >99% 的近常数二值字段；1个是缺失率52%填充后值域极窄

**特征工程执行顺序（固定，不能调换）：**
```
生成 miss 指示器（imputation 前）
    → SimpleImputer median 填充
    → VarianceThreshold 过滤
    → SMOTE（后续阶段加入）
    → model.fit
```

**方差的正确理解：** 方差衡量的是一列数据内部所有样本值与均值的偏离程度，与"类别间差异"无关。方差小意味着所有样本的值都堆在同一个位置，无论是否同类别，树模型都找不到有效的分裂点，因此过滤是合理的。

---

### 阶段 3：类别不平衡核心修复

**修改三：统一显式 class weight**

引入 `compute_class_weight('balanced')`：

$$w_c = \frac{N}{K \cdot n_c}$$

使每个类别对总损失的贡献各占 1/6：

| 类别 | 样本数 | 权重 |
|------|--------|------|
| 0 | 18,535 | 0.17 |
| 1 | 5 | **626** |
| 2 | 75 | 41.8 |
| 3 | 34 | 92.1 |
| 4 | 119 | 26.3 |
| 5 | 21 | 149.1 |

- **LGB**：删除 `is_unbalance=True`，改用 `sample_weight=class_weights[ytr]`
- **XGB**：补充 `sample_weight` 和 `sample_weight_eval_set`（修复了原始代码 bug）
- **CAT**：`SqrtBalanced` → 显式 `class_weights=list(cw)`

**修改四：Optuna 目标函数加 sample_weight**

三个 `tune_*` 函数的 `log_loss` 调用全部加 `sample_weight=class_weights[yva]`，使调参方向与训练目标一致，TPE sampler 不再把"全预测 class-0"视为好解。

**一个需要注意的陷阱：** LGB 的 `class_weight` 参数和 `sample_weight` 参数不能同时传，内部会相乘导致权重翻倍（class-1 变成 626²），引发 `best_split_info.left_count > 0` 崩溃。修复：只保留 `sample_weight`，删掉模型参数里的 `class_weight`。

**运行结果对比：**

| 指标 | 阶段0 | 阶段3 |
|------|-------|-------|
| OOF log-loss（unweighted） | 0.081（虚假） | LGB:0.641 / XGB:1.234 / CAT:1.339 |
| OOF log-loss（加权） | — | 1.587 |
| LGB argmax class-0 数量 | 18,789/18,789 | 15,151/18,789 |
| XGB argmax class-0 数量 | 18,789/18,789 | 11,144/18,789 |
| CAT argmax class-0 数量 | 18,789/18,789 | 8,830/18,789 |
| 少数类 accuracy | 0% | LGB:20% / XGB:32% / CAT:38% |

**退化问题已解决。** unweighted log-loss 数值上升是预期内的正确行为——模型开始为少数类分配概率，多数类 class-0 的概率被稀释，整体均值自然上升。

---

### 阶段 4：正则化参数范围调整（进行中）

**背景：**
class-0 召回率只有 0.582，7751 个真实 class-0 被错判为其他类，说明 class weight=626 导致矫枉过正。同时 class-1 召回率为 0，5个样本无论权重多高都无法支撑有意义的学习。

**修改五：Optuna 搜索范围收窄（防过拟合）**

| 模型 | 参数 | 原范围 | 新范围 | 理由 |
|------|------|--------|--------|------|
| LGB | `num_leaves` | 31-255 | 31-127 | 减少叶子数防止为少数类单独建叶 |
| LGB | `max_depth` | 4-12 | 4-10 | `num_leaves` 是主控，depth 作为硬上限 |
| LGB | `min_child_samples` | 5-50 | 10-100 | 每个叶子至少10个样本才能分裂 |
| XGB | `max_depth` | 3-10 | 3-8 | 同上 |
| XGB | `min_child_weight` | 1-30 | 5-50 | 加权后单个少数类样本权重已很大 |
| CAT | `depth` | 4-10 | 4-8 | 同上 |
| CAT | `min_data_in_leaf` | 无 | 10-100 | 原来缺失此参数，新增 |

**修改六：alpha 缩放因子纳入 Optuna 搜索**

引入 `alpha ∈ [0.1, 1.0]`，控制 class weight 的矫正力度：

```
effective_weight = 1 + alpha × (balanced_weight - 1)
```

- `alpha=1.0`：完整 balanced weight（class-1 权重 626）
- `alpha=0.1`：轻度矫正（class-1 权重约 63）
- 三个模型各自独立搜索最优 alpha，LGB 预期倾向较小 alpha（保多数类），XGB/CAT 预期较大 alpha（更激进识别少数类）

**修改七：SMOTE 过采样（折内执行）**

将样本数不足 50 的少数类（class-1/3/5）通过邻居插值扩充到 50 个：

```python
# 执行位置：preprocess 之后，model.fit 之前，严格在训练折内
Xtr, Xva, Xte = preprocess(Xtr, Xva, Xte)   # 先填充
Xtr, ytr = apply_smote(Xtr, ytr)              # 再过采样
model.fit(Xtr_aug, ytr_aug, ...)              # 验证集用原始真实样本
```

- `k_neighbors = min(折内最少少数类样本数-1, 5)`，防止 class-1 只有4个样本时 k 超界
- 目标：通过增加样本数量减少对极端高权重的依赖，alpha 与 SMOTE 协同工作

---

## 三、技术选型总结

### 模型架构

```
原始数据 (137维)
    ↓
特征工程（+4衍生特征 +58 miss指示器）= 199维
    ↓
[fold 内部]
  异常值裁剪（1%/99%分位数）
  SimpleImputer median 填充
  VarianceThreshold(0.01) 过滤  → ~180维
  SMOTE 过采样（训练折专用）
    ↓
Optuna 调参（TPE，80 trials，目标：加权 log-loss）
搜索空间包含：模型超参 + alpha（class weight 力度）
    ↓
Stratified 5-Fold OOF 训练
  LightGBM（leaf-wise GBDT，GPU）
  XGBoost（level-wise，CUDA）
  CatBoost（symmetric trees，GPU）
    ↓
scipy.optimize 加权融合（SLSQP）
    ↓
submission.csv
```

### 为什么用 GBDT 三件套

- **LGB**：leaf-wise 生长，高维稀疏特征下收敛快，适合 EHR 数据
- **XGB**：level-wise，更保守，方差更小，与 LGB 形成互补
- **CAT**：对称树 + 有序目标统计，对极端不平衡有内置的 class_weights 支持
- **三者集成**：各模型犯错的样本不完全相同，集成后同时降低偏差和方差

### 为什么用 Optuna

网格搜索在高维超参空间效率极低（指数爆炸）。Optuna 使用 TPE Sampler（贝叶斯优化），基于已有 trial 结果构建代理模型，智能选择下一个 trial 点。80次 trial 可接近网格搜索 1000 次的效果。

### 为什么用 OOF

每个样本的预测来自未见过它的模型，是无偏估计，可作为融合权重优化的可靠依据。直接用训练集预测会严重过拟合，导致融合权重虚高。

---

## 四、设计亮点

**1. 缺失信息双重利用**
missing indicator 在 imputation 之前生成，同时保留了"这个值缺失"的信息（indicator）和"这个值是多少"的信息（填充后的列）。方差过滤统一处理，真正有缺失信号的指示器（p*(1-p) 方差较大）自动保留。

**2. alpha 与 SMOTE 协同设计**
class weight 解决"梯度权重"问题，SMOTE 解决"样本绝对数量"问题，两者分工明确。alpha 作为连续参数纳入 Optuna 搜索，让数据自己决定矫正力度，比固定用 balanced weight 更灵活。

**3. 严格的数据泄露防护**
所有 fit 操作（裁剪分位数、SimpleImputer、VarianceThreshold、SMOTE）均只在训练折上执行，验证折和测试集只做 transform。这是 OOF 评估可信的前提。

**4. 加权 log-loss 贯穿全流程**
Optuna 目标函数、fold 内评估、OOF 评估、融合权重优化，全部使用相同的 `sample_weight=class_weights[y]`，确保每个环节的优化方向一致。

---

## 五、难点分析

**难点1：极端类别不平衡下的评估指标失真**

class-0 占 98.65%，全局 log-loss 会被多数类主导。模型退化为"全预测 class-0"时，unweighted log-loss 约 0.093，看起来"还行"。需要用 加权 log-loss 和少数类 recall 才能真实反映模型质量。这个问题在阶段0中导致了严重误判。

**难点2：class weight 的力度权衡**

class-1 权重 626 从数学上保证了各类均等贡献，但在实践中导致 class-0 召回率从 ~100% 降到 58%，大量多数类样本被误判。alpha 缩放是应对这个权衡的方案，但最优 alpha 只能靠搜索，无法事先确定。

**难点3：LGB + class_weight 与 sample_weight 的冲突**

LightGBM 内部将 `class_weight` 和 `sample_weight` 相乘，同时传入两者导致权重翻倍，引发 `best_split_info.left_count > 0` 断言错误。这个 bug 隐蔽性强，错误信息指向 C++ 底层代码，需要熟悉 LGB 源码才能定位。

**难点4：SMOTE 在极小样本下的局限性**

class-1 只有5个样本，在5折交叉验证中某折训练集最多4个。SMOTE 在4个点之间插值，生成的合成样本的可信度很低——4个点无法描述一个类别在180维空间中的真实分布。SMOTE_MIN_SAMPLES=50 意味着从4个真实点生成46个合成点，插值距离可能很远，存在引入噪声的风险。

---

## 六、现存问题与优化点

### 问题1：class-1 本质上无法被可靠学习

5个样本在180维空间里，SMOTE 插值可信度极低，任何算法都难以学到稳定的决策边界。当前 recall=0 是预期内的结果。

**可能的方向：**
- 考虑将 class-1 并入语义最近的类别（如 class-3），减少类别数到5类
- 或者放弃对 class-1 的独立预测，用 calibration 后的概率平摊给相邻类

### 问题2：当前结果（阶段3）没有运行 SMOTE+alpha 版本

阶段4的代码（SMOTE + alpha）已写完但尚未运行，所有指标仍是阶段3的结果（无 SMOTE、固定 alpha=1）。需要重新跑一轮才能得到最新指标。

### 问题3：融合权重中 LGB 被完全压到0

融合权重：LGB=0、XGB=42.6%、CAT=57.4%。LGB 的 minority_acc 只有 20%，在加权 log-loss 下被 scipy.optimize 完全淘汰。说明 LGB 对少数类的矫正不足，即使调参也无法弥补。

**可能的方向：**
- LGB 改为专注多数类（用较小 alpha），作为"保底"模型，与 XGB/CAT 形成更明确的分工
- 或直接只用 XGB + CAT 两模型融合

### 问题4：折内 class-1 样本数不稳定

5折切分后，某些折的训练集里 class-1 可能只有3-4个样本（甚至0个）。当某折 class-1 为0时，SMOTE 无法为该类生成样本，该折的 OOF 预测对 class-1 完全盲目。

**可能的方向：**
- 将5折改为10折，减少每折丢失少数类样本的概率
- 在 fold 切分时对 class-1 做特殊处理，确保每折都至少有1个 class-1 样本

### 问题5：验证指标与提交指标的口径差异

当前用加权 log-loss 评估模型，但竞赛最终评分是 unweighted log-loss。两者优化方向有偏差：加权 log-loss 鼓励模型更多关注少数类，可能在 unweighted 评分上反而因为多数类被稀释而变差。

**可能的方向：**
- 同时记录 weighted 和 unweighted 两个指标，跟踪两者的变化趋势
- 最终提交前，用 unweighted log-loss 对融合权重做最后一次优化

### 问题6：SMOTE_MIN_SAMPLES=50 是经验值，未经验证

将少数类扩充到50个是拍脑袋的数字，没有理论依据也没有通过实验验证。这个值如果太小，class-1 信号仍然不足；如果太大，合成样本距离真实样本太远，引入的噪声超过收益。

**可能的方向：**
- 将 SMOTE_MIN_SAMPLES 也纳入 Optuna 搜索范围（比如 20-200）

---

*文档生成时间：2026-05-18*
*对应代码状态：main.py（SMOTE+alpha 版本，阶段4代码已写完，尚未运行）*
