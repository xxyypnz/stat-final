# 环境配置与运行指南

## 1. 环境要求

- Python 3.8 +
- 推荐使用 conda 或 venv 隔离环境

## 2. 安装依赖

```bash
pip install lightgbm xgboost catboost optuna scikit-learn scipy pandas numpy
```

或使用 requirements.txt（如已提供）：

```bash
pip install -r requirements.txt
```

## 3. 目录结构

```
final-project/
├── main.py                  # 主训练脚本
├── dataset/
│   ├── training_dataset.csv
│   ├── test_dataset.csv
│   └── sample_submission_2.csv
├── outputs/                 # 自动创建，存放结果
│   ├── submission.csv       # 最终提交文件
│   ├── metrics.json         # 各模型指标
│   ├── oof_lgb/xgb/cat.npy  # OOF 预测值（用于分析）
│   └── oof_y.npy
├── guideline.md
├── README.md
├── report.md
├── script.md
└── analysis_report.html
```

## 4. 运行步骤

### 完整流程（一键运行）

```bash
python main.py
```

脚本将自动完成以下阶段，并在终端打印带时间戳的日志：

| 阶段 | 说明 |
|------|------|
| STAGE 1 | 数据加载与基本统计 |
| STAGE 2 | 特征工程（衍生特征 + 缺失值指示器） |
| STAGE 3 | Optuna 超参数搜索（LGB / XGB / CAT 各 40 trials） |
| STAGE 4 | Stratified 5-Fold OOF 训练 |
| STAGE 5 | scipy.optimize 加权融合 |
| STAGE 6 | 概率校准评估 |
| STAGE 7 | 生成 submission.csv |

### 调整搜索强度

打开 `main.py`，修改顶部常量：

```python
OPTUNA_TRIALS = 40   # 改为 80 可获得更优参数，约多花 2× 时间
N_FOLDS       = 5    # 交叉验证折数
```

## 5. 预期运行时间

| 机器配置 | 估计时间 |
|---------|---------|
| 8 核 CPU，16 GB RAM | 约 30–60 分钟 |
| 带 GPU（CatBoost task_type=GPU） | 约 15–25 分钟 |

## 6. 输出文件说明

- `outputs/submission.csv`：可直接提交，格式与 `sample_submission_2.csv` 完全一致
- `outputs/metrics.json`：各模型 OOF log-loss 及最优融合权重
- `outputs/oof_*.npy`：OOF 预测矩阵，可用于后续 stacking 或分析

## 7. 常见问题

**Q: 内存不足？**  
A: 将 `use_iterative=False`（`preprocess` 函数默认值），减少 RAM 占用；或减少 `N_FOLDS`。

**Q: 想跳过调参直接用默认参数？**  
A: 将 `OPTUNA_TRIALS = 1` 可快速跑通全流程验证环境。

**Q: CatBoost 安装失败？**  
A: `pip install catboost --no-build-isolation`
