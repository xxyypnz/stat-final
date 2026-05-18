# Claude 会话交接文档

## 项目基本情况

EHR 6分类任务，18,789 训练样本（137维特征）+ 5,000 测试样本。
评估指标：multi-class log-loss（越小越好）。
**严重类别不平衡**：class 0 占 98.65%，class 1 仅 5 个样本，class 2-5 共 249 个。

Pipeline：`main.py` 一键运行，GPU 加速，约 30-60 分钟。

## 当前结果（已完成的训练）

`outputs/metrics.json` 记录：

| 模型 | OOF log-loss |
|------|-------------|
| LightGBM | 0.08100 |
| XGBoost | 0.08027 |
| CatBoost | 0.20223 |
| **融合后** | **0.08017** |

融合权重：LGB 22.3%，XGB 77.0%，CAT 0.7%

## 核心问题：模型完全退化

**表现**：三个模型对全部 18,789 个训练样本的 argmax 预测均为 class 0，即"全预测 class-0"。
整体 log-loss 看起来"还行"，实为虚假——少数类 log-loss 高达 **5.18**，多数类仅 0.011。

### 已确认的根本原因（按严重程度）

**1. XGBoost 完全没有不平衡处理【代码 bug】**
- `main.py:369-380`，`XGBWrapper` 未传入任何 `class_weight` 或 `sample_weight`
- README 声称"依赖 scale_pos_weight"但实现里根本没有

**2. Optuna 调参在优化"退化解"**
- 三个 `tune_*` 函数的目标函数是全局 `log_loss`
- 极端不平衡下，"全预测 class-0"已能达到 ~0.093，TPE sampler 选参方向错误
- 调参阶段本身在强化退化

**3. LightGBM `is_unbalance=True` 力度严重不足**
- class-1 只有 5 个样本，5-fold 后每折训练集最多 4 个
- 梯度压力完全被多数类主导

**4. CatBoost 用了 `SqrtBalanced` 而非 `Balanced`**
- `main.py:289,389` 两处
- `SqrtBalanced`（权重 ∝ 1/√freq）矫正力度不够，导致 CAT 表现也很差，被融合权重压到 0.7%

**5. Early stopping 提前终止**
- 模型前几十轮就能靠"全预测 class-0"触发 early stopping
- 少数类信号没有机会被学习

## 已完成的修改（main.py 已更新）

### 修改点及依据

**1. missing indicator：对所有有缺失的列全部生成（`engineer_features`）**
- 原代码：只对缺失率>30%的列生成，漏掉低缺失率列的缺失信号
- 修改后：对所有缺失率>0的原始列生成 `miss_*` 指示器，在 imputation 之前做（填充后信息永久丢失）
- 不做人工阈值筛选，依赖后续 VarianceThreshold 和模型正则化自动淘汰

**2. VarianceThreshold(0.01) 加入 `preprocess()`**
- 原代码：无此步骤，高缺失列填充后成为近零方差的常数噪声列
- 修改后：median 填充后统一过滤方差<0.01的列，fit only on X_tr
- 实测：195列 → 176列，过滤掉19列常数噪声

**3. 统一显式 class weight（`get_class_weights` + 三个 Wrapper）**
- LGB：`is_unbalance=True` → `class_weight=dict + sample_weight=cw[ytr]`
- XGB：原本完全无处理 → `sample_weight=cw[ytr]` + `sample_weight_eval_set`
- CAT：`SqrtBalanced` → `class_weights=list(cw)`（Balanced）
- 效果：class-0 权重0.2，class-1 权重626，各类对总损失贡献各占1/6

**4. Optuna 目标函数加 `sample_weight`（三个 `tune_*` 函数）**
- 原代码：`log_loss(yva, pred)`，少数类在调参目标中权重与样本数成正比（即极小）
- 修改后：`log_loss(yva, pred, sample_weight=class_weights[yva])`，调参方向与训练一致

**5. OOF 和融合的 log_loss 评估也加 `sample_weight`**
- 让报告的指标真实反映少数类识别能力，而不是被多数类掩盖

## 下次会话需要做的事

### 修复方向（需要重写 main.py 的相关部分）

1. **XGBoost**：补充 `class_weight` 计算（`sklearn.utils.class_weight.compute_class_weight`），或用 `sample_weight` 参数在 `fit()` 时传入

2. **LightGBM**：把 `is_unbalance=True` 改为显式 `class_weight` 字典，对 class-1（5个）给予极大权重

3. **CatBoost**：`SqrtBalanced` → `Balanced`

4. **Optuna 目标函数**：在 `log_loss` 计算时加 `sample_weight`，让少数类样本对调参目标有更大影响；或改为在少数类 log-loss 和整体 log-loss 的加权组合上优化

5. **可选**：考虑在 OOF 训练中对少数类做 SMOTE 过采样（仅在训练折内），或把 5-fold 改为更多折以保证每折训练集都有少数类样本

### 验证方式
修复后运行，检查：
```python
pred_class = oof_blend.argmax(axis=1)
{c: (pred_class==c).sum() for c in range(6)}  # 应该不再全是 class 0
```
以及少数类 log-loss 应当从 5.18 显著下降。

## 关键文件位置

- `main.py` — 全部训练逻辑，需要修改的主文件
- `outputs/oof_*.npy` — 已保存的（有问题的）OOF 预测，修复后会被覆盖
- `outputs/metrics.json` — 当前指标记录
- `outputs/submission.csv` — 当前提交（有问题，全预测 class-0）
- `export_oof_predictions.py` — 导出 OOF 预测到 CSV，用于验证
- `analyze_submission_class0.py` — 检查 submission 中 class-0 比例
