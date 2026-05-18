# Codex Project Handoff

## 1. 当前项目目标

这是一个 EHR 六分类项目。

- 训练数据：`dataset/training_dataset.csv`
- 测试数据：`dataset/test_dataset.csv`
- 提交文件：`outputs/submission.csv`
- 主程序：`main.py`
- 目标指标：多分类 `log_loss`

当前代码流程是：

1. 读入训练集和测试集
2. 做特征工程
3. 用 Optuna 分别调 `LightGBM / XGBoost / CatBoost`
4. 用 5 折 OOF 训练得到训练集概率预测
5. 用 `scipy.optimize` 做加权融合
6. 输出测试集概率提交文件


## 2. 我已经完成的理解与检查

我已经完整阅读并理解了以下文件：

- `main.py`
- `prompt.txt`
- `README.md`
- `guideline.md`
- `report.md`
- `script.md`
- `deep_dive_01_foundation.md`
- `deep_dive_02_preprocess_optuna.md`
- `deep_dive_03_oof_blending.md`
- `deep_dive_04_calibration_summary.md`
- `analysis_report.html`

同时也检查了：

- `dataset/training_dataset.csv` 表头和结构
- `dataset/test_dataset.csv` 表头和结构
- `dataset/sample_submission_2.csv`
- `outputs/metrics.json`
- `outputs/oof_lgb.npy`
- `outputs/oof_xgb.npy`
- `outputs/oof_cat.npy`
- `outputs/oof_y.npy`
- `outputs/submission.csv`


## 3. 代码与文档的关键事实

### 3.1 列名编码问题

训练集/测试集 CSV 实际不是标准 UTF-8，`main.py` 用：

```python
pd.read_csv(..., encoding="utf-8", encoding_errors="replace")
```

因此部分中文列名会乱码。  
`engineer_features()` 里不是靠中文列名，而是靠列位置索引定位：

- 第 30 列：收缩压
- 第 31 列：舒张压
- 第 32 列：心率
- 第 35 列：身高
- 第 36 列：体重

### 3.2 特征工程

`engineer_features()` 新增了：

- `feat_pulse_pressure`
- `feat_map`
- `feat_bmi`
- `feat_shock_index`

并对缺失率大于 `0.3` 的原始列新增缺失指示器：

```python
feat_missing_<原列名>
```

### 3.3 预处理逻辑

`preprocess()` 每个 Fold 内执行：

- 对连续列做 `1% / 99%` 分位数裁剪
- 默认用 `SimpleImputer(strategy="median")`
- `IterativeImputer` 只是可选，没有在主流程里启用

### 3.4 校准没有真正实现

`calibrate_and_evaluate()` 目前只打印 blended OOF 的 `log_loss`，没有真正做概率校准。


## 4. 已新增的辅助脚本

### 4.1 `analyze_submission_class0.py`

作用：统计 `submission.csv` 中最终预测为 0 类的样本数与比例。

运行：

```bash
python analyze_submission_class0.py
```

已验证结果：

- `outputs/submission.csv`
- 总样本：`5000`
- 预测为 0 类：`5000`
- 占比：`100%`

### 4.2 `export_oof_predictions.py`

作用：导出训练集上的 OOF 概率预测，方便和 `label` 对照。

输出文件：

- `outputs/train_oof_predictions.csv`

包含字段：

- ID 列
- `label`
- `pred_class`
- `pred_confidence`
- `is_correct`
- `prob_0` ~ `prob_5`

运行：

```bash
python export_oof_predictions.py
```

已验证结果：

- 行数：`18789`
- `pred_class` 全部为 `0`
- `Accuracy` 约 `98.6481%`

这个高准确率没有意义，因为训练集本身 `98.648%` 就是 0 类。


## 5. 目前最重要的诊断结论

### 5.1 当前不是只有 submission 出问题

问题不是单纯出在测试集预测。  
训练集的 OOF 概率预测也几乎全部 `argmax = 0`。

已确认：

- `oof_lgb.npy` 的 `argmax` 全部为 `0`
- `oof_xgb.npy` 的 `argmax` 全部为 `0`
- `oof_cat.npy` 只有 1 行不是 `0`
- 融合后 `train_oof_predictions.csv` 的 `pred_class` 全部为 `0`

所以问题不是融合脚本单独造成的，而是上游模型本身就已经塌缩到“几乎永远判 0 类”。

### 5.2 当前真实指标

`outputs/metrics.json` 当前内容：

```json
{
  "ll_lgb": 0.0810046318364987,
  "ll_xgb": 0.08027047338293558,
  "ll_cat": 0.20223482230156375,
  "ll_blend": 0.08017368262292926,
  "weights_lgb": 0.22282584694708973,
  "weights_xgb": 0.7699413368831294,
  "weights_cat": 0.007232816169780982
}
```

含义：

- XGB 是当前最强单模型
- CAT 很差，因此融合基本不给它权重
- 融合权重几乎都压在 `LGB + XGB` 上
- 而 `LGB + XGB` 本身 OOF `argmax` 已经全是 0

### 5.3 模型并不是“完全没学到”

虽然 `argmax` 全是 0，但概率层面不是完全没有少数类信号。

例如在 blended OOF 中：

- 真正的 class 5 样本，`prob_5` 的平均值约 `0.0407`
- 而 class 5 先验只有约 `0.0011`

这说明模型确实学到了一点少数类信息，但远不足以让少数类概率超过 class 0。

也就是说：

- `log_loss` 还能下降
- 但 `argmax` 永远还是 0


## 6. 我认为的主要问题源头

这是目前最关键的诊断结论，后续改代码应从这里入手。

### 6.1 LightGBM 的类别不平衡处理可能无效

代码中 LGB 用的是：

```python
"objective": "multiclass"
"is_unbalance": True
```

但根据官方文档，`is_unbalance` 主要用于 `binary` / `multiclassova`，对当前这种 `multiclass` 写法并不能按预期完成多分类重加权。

这意味着 LGB 当前大概率没有真正执行你想要的类别平衡。

### 6.2 XGBoost 根本没有做有效的多分类类别重加权

XGB 当前没有使用：

- `sample_weight`
- 每类权重映射
- 其他多分类重加权机制

只是普通地最小化整体 `mlogloss`。

而当前数据：

- class 0: `18535`
- class 1: `5`
- class 2: `75`
- class 3: `34`
- class 4: `119`
- class 5: `21`

在这种极端不平衡下，不加有效权重，模型天然会偏向 class 0。

### 6.3 融合层进一步压低了少数类影响

融合层直接在 OOF 上最小化整体 `log_loss`，而当前最优权重大量压给 XGB：

- `weights_xgb ≈ 0.77`
- `weights_cat ≈ 0.007`

所以即使 CatBoost 比前两个模型更愿意给少数类一点概率，最终也几乎被融合器彻底抛弃。

### 6.4 目标函数和数据分布共同允许了“全判 0”

这个项目最容易误判的地方是：

- `argmax` 全是 0 看起来非常糟糕
- 但整体 `log_loss` 却仍然不算很差

这是因为：

- 数据集 `98.648%` 都是 0 类
- 模型即使总是把 0 类概率放最大，只要还能给少数类留一点比先验更高的概率，整体 `log_loss` 就可能继续下降

所以现在的问题不是“程序没跑通”，而是“优化目标在极端不平衡下把模型带到了一个错误但局部合理的方向”。


## 7. `.gitignore` 已完成

已经新增：

- `.gitignore`

当前忽略内容包括：

- `dataset/`
- `outputs/`
- `catboost_info/`
- `__pycache__/`
- `.claude/`
- 常见虚拟环境目录

如果之后想上传示例输出文件，需要重新调整 `.gitignore`。


## 8. 下一次会话应优先做的事

后续优先级建议如下。

### 优先级 1：修复类别不平衡处理

重点检查并修改：

- LightGBM：改为真正支持多分类的 `class_weight` 或实例权重方案
- XGBoost：显式传入 `sample_weight`
- CatBoost：确认 `auto_class_weights` 的配置是否合适

核心目标：

- 让少数类在训练损失中被真正放大
- 避免模型只学会“永远预测 0”

### 优先级 2：增加诊断输出

建议补充这些分析：

- 每个真实类别的召回率
- 混淆矩阵
- 每个类别对应列概率的均值和分布
- 各单模型与融合模型的 per-class 指标

这样能快速判断每次改动是否真的帮助了少数类。

### 优先级 3：重新考虑优化目标

如果目标仍然只盯整体 `log_loss`，即使修复了权重，也可能继续偏向 0 类。

可考虑：

- 类别加权版 `log_loss`
- 训练阶段做更强的类权重
- 融合阶段不只看总体 `log_loss`

### 优先级 4：必要时重新设计融合

当前融合器完全服从整体 `log_loss`，会自动压制少数类更敏感但整体 loss 稍差的模型。

后续可评估：

- 是否限制最小权重
- 是否改为基于 per-class 表现的融合
- 是否先修单模型，再重新看融合是否仍有必要


## 9. 下次会话建议的开场方式

下次恢复时，建议先让我阅读本文件，然后继续。

推荐直接说：

```text
请先阅读 codex_project_handoff.md，然后继续协助我修复这个项目中“几乎全预测为 0 类”的问题。
```

这样可以最快恢复上下文。
