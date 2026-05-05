# EHR 6-Class Classification — Project README

## 项目背景

电子病历（EHR）数据具有高维、高缺失、严重类别不平衡等特点，对机器学习模型提出了独特挑战。本项目基于 18,789 例临床样本，构建 6 分类预测模型，目标评估指标为 **多类别 Log-Loss**（越小越好）。

## 核心架构

```
原始数据 (137维)
    │
    ▼
特征工程 (+衍生特征 +缺失值指示)
    │
    ▼
Stratified 5-Fold OOF 训练
    ├─ LightGBM  (leaf-wise GBDT)
    ├─ XGBoost   (level-wise GBDT)
    └─ CatBoost  (symmetric trees)
    │
    ▼
scipy.optimize 最优权重融合
    │
    ▼
概率归一化 & 提交
```

## 特征工程逻辑

| 特征 | 公式 | 临床意义 |
|------|------|---------|
| 脉压差 (Pulse Pressure) | SBP − DBP | 动脉硬化程度指标 |
| 平均动脉压 (MAP) | DBP + PP/3 | 器官灌注压代理指标 |
| BMI | 体重 / 身高² | 肥胖相关风险因子 |
| 休克指数 | 心率 / SBP | 血流动力学不稳定性 |
| 缺失值指示器 | isnull → 0/1 | 将"缺失"本身编码为信息 |

**为什么构建衍生特征？** 树模型每次分裂只能利用单变量阈值，无法直接捕捉 SBP 与 DBP 之间的差值关系。显式构建 `pulse_pressure = SBP - DBP` 为模型提供更直接的分裂候选，通常可带来 1–3% 的性能提升。

## 算法选择

### 为什么用 GBDT 三件套？

- **LightGBM**：leaf-wise 生长策略，在高维稀疏特征下收敛快，适合 EHR 数据
- **XGBoost**：level-wise 策略，更保守、方差更小，与 LGB 互补
- **CatBoost**：对称树 + 有序目标统计，原生处理类别特征；`auto_class_weights=Balanced` 自动应对类别不平衡
- **三者集成**：每个模型"错误"的样本不完全相同，集成后偏差-方差都降低

### 为什么用 Optuna？

网格搜索在高维超参空间效率极低（指数爆炸）。Optuna 使用贝叶斯优化（TPE Sampler）：基于已有试验结果构建代理模型，智能选择下一个试验点，通常用 40 次试验即可接近网格搜索 1000 次的效果。

## Log-Loss 数学背景

$$\mathcal{L} = -\frac{1}{N} \sum_{i=1}^{N} \sum_{c=0}^{5} y_{ic} \log p_{ic}$$

- $y_{ic}$：样本 $i$ 是否属于类别 $c$（0 或 1）
- $p_{ic}$：模型预测样本 $i$ 属于类别 $c$ 的概率

**关键约束**：$\sum_{c=0}^{5} p_{ic} = 1$，通过 Softmax 或归一化保证。

Log-Loss 对置信错误的样本惩罚极重（$\log(0) = -\infty$），因此精确的概率估计（而非仅排名）对分数影响巨大。这正是为什么我们使用加权融合（而非投票）和概率校准的原因。

## 严重类别不平衡处理

数据集中类别 0 占 98.6%，类别 1-5 极少（最少仅 5 个样本）。应对措施：

1. **LightGBM** `is_unbalance=True`：自动对少数类上采样
2. **CatBoost** `auto_class_weights=Balanced`：按频率倒数分配权重
3. **XGBoost**：依赖 `scale_pos_weight` 的多类扩展
4. **Stratified K-Fold**：确保每折的类别比例一致，防止某折完全没有少数类

## OOF（Out-of-Fold）机制

```
Fold 1: [va] [tr] [tr] [tr] [tr]  → predict va → OOF[0:n/5]
Fold 2: [tr] [va] [tr] [tr] [tr]  → predict va → OOF[n/5:2n/5]
...
Fold 5: [tr] [tr] [tr] [tr] [va]  → predict va → OOF[4n/5:n]
```

OOF 预测覆盖全部训练集，且每个样本的预测来自**未见过它的模型**，因此可作为无偏估计用于融合权重优化和最终性能评估。

## 数据泄露防护

每个 Fold 内，`preprocess()` 函数仅在训练折上调用 `.fit()`，对验证折和测试集仅做 `.transform()`。异常值剪裁的分位数也只从训练折计算。
