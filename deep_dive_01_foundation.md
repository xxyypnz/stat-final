# 深度拆解 Vol.1 — 整体框架 · 数据加载 · 特征工程

> 本系列文档逐轮深挖 main.py，每轮聚焦 1–2 个模块。
> 阅读顺序：先看"全局执行流"，再按模块深入。

---

## 一、全局执行流

```
python main.py
    │
    └─► main()
          │
          ├─ load_data()                    # Stage 1：读数据，分离特征/标签/ID
          │
          ├─ engineer_features(X)           # Stage 2：构造衍生特征（训练+测试各做一次）
          ├─ engineer_features(X_test)
          │
          ├─ tune_lgb(X, y)                 # Stage 3：Optuna 搜最优超参（内嵌3折CV）
          ├─ tune_xgb(X, y)
          ├─ tune_cat(X, y)
          │
          ├─ train_oof(LGBWrapper, ...)     # Stage 4：5折OOF正式训练，产出：
          ├─ train_oof(XGBWrapper, ...)     #   oof_preds[N_train, 6]  — 训练集无偏预测
          ├─ train_oof(CATWrapper, ...)     #   test_preds[N_test, 6]  — 测试集预测均值
          │
          ├─ optimise_weights(oofs, y)      # Stage 5：scipy求最优融合权重
          ├─ blend(preds_list, weights)     #           加权平均，行归一化
          │
          ├─ calibrate_and_evaluate(...)    # Stage 6：评估概率质量（当前为评估模式）
          │
          └─ 生成 submission.csv            # Stage 7：写提交文件，概率和校验
```

**关键数据流**（贯穿全程的变量）：

| 变量 | 形状 | 含义 |
|------|------|------|
| `X` | (18789, 183) | 训练特征矩阵（经特征工程后） |
| `X_test` | (5000, 183) | 测试特征矩阵 |
| `y` | (18789,) | 标签，整数 0–5 |
| `oof_lgb` | (18789, 6) | LGB 在训练集上的 OOF 概率预测 |
| `test_lgb` | (5000, 6) | LGB 在测试集上的概率预测（5折均值） |
| `weights` | (3,) | 三模型的最优融合权重 |
| `test_blend` | (5000, 6) | 最终融合后的测试集概率，写入提交 |

---

## 二、全局常量与路径（第 39–52 行）

```python
ROOT = Path(__file__).parent     # main.py 所在目录
DATA = ROOT / "dataset"
OUT  = ROOT / "outputs"
OUT.mkdir(exist_ok=True)         # 不存在就创建，存在也不报错

N_FOLDS       = 5    # 外层 OOF 折数
N_CLASSES     = 6    # 类别数
SEED          = 42   # 所有随机操作的种子，保证复现性
OPTUNA_TRIALS = 40   # 每个模型的超参搜索次数
```

**为什么把常量放顶部而不是散在函数里？**
集中管理，改一处全局生效。比如想把折数从 5 改成 10，只需改 `N_FOLDS = 10`，
不用在代码里找 7 个地方。

---

## 三、Stage 1：数据加载（第 58–90 行）

### 3.1 读取三个 CSV

```python
train = pd.read_csv(TRAIN_PATH, encoding="utf-8", encoding_errors="replace")
test  = pd.read_csv(TEST_PATH,  encoding="utf-8", encoding_errors="replace")
sub   = pd.read_csv(SUB_PATH,   encoding="utf-8", encoding_errors="replace")
```

**`encoding_errors="replace"`** 的作用：
原始 CSV 是 GBK 编码（中文列名），但我们用 UTF-8 读取。
无法解码的字节会被替换为 `\ufffd`（乱码占位符）而不是直接报错崩溃。
这意味着**列名会变成乱码**，但**数值内容不受影响**，模型照常运行。

### 3.2 ID 与标签的分离

```python
id_col_train = train.columns[0]   # 第0列是病历ID（如 16248）
label_col    = "label"            # 最后一列名确实叫 "label"（ASCII，不受编码影响）

train_ids = train[id_col_train].values   # shape: (18789,)，保存用于提交
test_ids  = test[test_id_col].values     # shape: (5000,)

y = train[label_col].values.astype(int)  # shape: (18789,)，强制转整数
```

**为什么要单独保存 ID？**
提交文件格式要求第一列是 ID，不参与建模。如果不提前拿出来，
后面特征矩阵里混入 ID 列，模型会把病历编号当特征学习——这是严重错误。

### 3.3 特征列选取与对齐

```python
feat_cols = [c for c in train.columns if c not in [id_col_train, label_col]]
# 结果：137 列特征（去掉ID和label）

X_train = train[feat_cols].copy()
X_test  = test[[c for c in feat_cols if c in test.columns]].copy()
```

注意 `test` 里没有 `label` 列，所以 `feat_cols` 里的列在 test 里基本都有。
`.copy()` 确保后续修改不会影响原始 DataFrame（Python 的引用语义陷阱）。

**列对齐（第 81–84 行）**：
```python
missing_in_test = set(feat_cols) - set(X_test.columns)
for mc in missing_in_test:
    X_test[mc] = np.nan      # 训练有但测试没有的列，填 NaN
X_test = X_test[feat_cols]  # 强制按训练集列顺序排列
```

这是**防御性编程**：确保训练集和测试集列数、列顺序完全一致，
否则模型在 predict 时会因为特征对不上而报错。

---

## 四、Stage 2：特征工程（第 96–146 行）

### 4.1 为什么在 Fold 分割之前做特征工程？

这里做的特征（脉压差、BMI 等）**只依赖同一行的其他特征值，不依赖跨样本的统计量**（不需要计算均值、分位数之类的全局参数）。因此在分折之前统一做没有数据泄露风险，而且省去了在每个 Fold 里重复计算的开销。

**对比**：异常值剪裁（clip）和填充（impute）用到了训练折的分位数/中位数——这类操作必须在 Fold 内做，放在 `preprocess()` 里。

### 4.2 用位置索引取列（第 111–118 行）

```python
def safe_col(idx):
    return cols[idx] if idx < len(cols) else None

sbp_col = safe_col(30)   # 第30列 = 收缩压
dbp_col = safe_col(31)   # 第31列 = 舒张压
hr_col  = safe_col(32)   # 第32列 = 心率
ht_col  = safe_col(35)   # 第35列 = 身高
wt_col  = safe_col(36)   # 第36列 = 体重
```

因为列名是乱码（GBK→UTF-8转码失败），无法用列名检索，
所以用**位置索引**（第几列）来定位临床指标。
`safe_col` 加了边界检查，防止列数比预期少时越界崩溃。

### 4.3 四个衍生特征的计算逻辑

**① 脉压差（Pulse Pressure）**
```python
X["feat_pulse_pressure"] = X[sbp_col] - X[dbp_col]
```
- 正常范围约 40 mmHg；> 60 提示动脉硬化
- **树模型为什么需要这个**：树每次只能用"单个特征 < 阈值"做分裂。
  如果模型想捕捉"SBP - DBP > 60"这个规律，
  用原始两列需要两层嵌套分裂；用 `feat_pulse_pressure` 一层即可。
  这直接减少了需要的树深度。

**② 平均动脉压（MAP）**
```python
X["feat_map"] = X[dbp_col] + (X[sbp_col] - X[dbp_col]) / 3.0
# 等价于 MAP = (SBP + 2*DBP) / 3
```
- 代表心动周期内平均灌注压，比单独的 SBP 或 DBP 更能反映器官供血
- 心脏收缩期占 1/3 时间，舒张期占 2/3，所以 DBP 权重更高

**③ BMI**
```python
ht = X[ht_col].clip(1.2, 2.5)   # 先 clip 再除，防止 0 或极端值导致 inf
wt = X[wt_col].clip(30, 200)
X["feat_bmi"] = wt / (ht ** 2)
```
- 注意这里的 clip 是局部的（不依赖训练集分位数），只是排除物理不可能的值
- 与 `preprocess()` 里基于分位数的 clip 不同，不存在泄露问题

**④ 休克指数（Shock Index）**
```python
sbp_safe = X[sbp_col].replace(0, np.nan)   # 先把0替换为NaN，防止除零
X["feat_shock_index"] = X[hr_col] / sbp_safe
```
- 正常 < 0.7；> 1.0 提示可能存在隐性休克
- `replace(0, np.nan)` 而不是 `clip(1, ...)` 的原因：
  SBP=0 是真实缺失/记录错误，不应该被强行改成 1，
  变成 NaN 后会在后续 imputation 中被填充。

### 4.4 缺失值指示器（第 140–143 行）

```python
miss_thresh = 0.3   # 缺失率超过 30% 的列才加指示器
for col in X.columns:
    if X[col].isnull().mean() > miss_thresh and "feat_" not in col:
        X[f"feat_missing_{col}"] = X[col].isnull().astype(np.int8)
        # 值：0 = 该样本有记录，1 = 该样本缺失
```

**背后逻辑**：
在 EHR 数据中，"某个检验项目有没有做"本身就是临床决策的结果。
例如 TnI（肌钙蛋白I）只在怀疑急性心肌梗死时才检测；
如果 `TnI` 缺失，通常意味着医生判断该患者风险低，未做检测。
这个"是否检测"的信息在填充之后会消失，但指示器把它保留了下来。

**为什么 threshold = 0.3？**
缺失率低于 30% 的列，"缺失"可能只是随机遗漏，信息含量低；
高缺失率的列才有系统性临床含义。这是经验阈值，可以调整。

**`"feat_" not in col` 的作用**：
防止对刚刚新建的衍生特征（如 `feat_pulse_pressure`）再建指示器，
因为衍生特征的缺失是由原始特征缺失传播来的，重复建指示器没有意义。

### 4.5 特征数量变化

| 阶段 | 特征数 |
|------|--------|
| 原始数据（去掉ID和label） | 137 |
| + 4个衍生特征 | 141 |
| + 缺失值指示器（约42列缺失率>30%） | ~183 |

实际运行日志显示是 183，与此吻合。

---

## 五、本轮要点回顾

```
load_data()
  ├─ encoding_errors="replace"  → 乱码列名不影响数值，靠位置索引取列
  ├─ 提前分离 ID                → 防止 ID 被当作特征学习
  └─ 列对齐                     → 防止训练/测试特征不一致报错

engineer_features()
  ├─ 在 Fold 分割前统一执行     → 因为不依赖跨样本统计，无泄露
  ├─ 位置索引取列               → 应对乱码列名
  ├─ 衍生特征                   → 给树模型提供更直接的分裂候选
  └─ 缺失指示器                 → 把"是否缺失"编码为显式信号
```

---

> **下一轮 Vol.2** 将深挖：
> - `preprocess()`：分位数 clip 的数学细节、两种填充方式的对比
> - `tune_lgb/xgb/cat()`：Optuna 内部机制、每个超参的含义与搜索范围的选择依据
