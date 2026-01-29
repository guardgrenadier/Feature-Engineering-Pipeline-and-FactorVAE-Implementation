# QuantStart: High-Performance Factor Research Framework

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Polars](https://img.shields.io/badge/Polars-Fast-orange.svg)
![DuckDB](https://img.shields.io/badge/DuckDB-SQL-yellow.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## 📖 Introduction

这是一个部署于个人pc的高性能量化研究框架，集成了从 **分钟级高频数据处理**、**异构因子计算引擎** 到 **FactorVAE 深度学习选股模型** 的全流程工作流。

本项目解决模型落地工程中的痛点：
1.  **计算瓶颈**：利用 **DuckDB + Polars** 的异构架构，实现高频因子的快速计算。
2.  **深度学习落地难**：通过 **3D 张量生成器**，打通从特征到符合FactorVAE模型要求的输入Tensor。
3.  **双模因子定义**：开发 **因子编译器**，支持字符串符号表达式和Polars Expr函数定义因子，实现逻辑与实现的解耦。
4.  **算子库**：开发一系列算子，支持常见的因子计算逻辑，具有高度扩展性，可追加自定义算子。算子间支持嵌套，解决了Polars目前.over()方法不支持嵌套的问题，同时保留公共表达式消除能力。
5.  **湖仓架构**：基于 **Hive Partitioning** (`category/trade_date`) 设计 L1 (原始行情) ， L2 (因子) ，L3（深度学习模型输入特征） 的分层存储架构。

---

## 🚀 Key Features 

### 1. 高性能异构计算引擎
*   **Architecture**: 采用 "SQL + DataFrame" 双层架构。
    *   **DuckDB**: 负责构建计算因子所需的复杂的 **Data Context**，利用SQL语法高效处理数据对齐场景，包括因子间的依赖，行业分类事件挂靠，以及指数特征调用。
    *   **Polars**: Polars利用 **Apache Arrow** 协议实现 **Zero-Copy (零拷贝)** 数据流转，通过 **LazyFrame** 的查询优化与 **SIMD** 向量化指令集，实现极致的因子计算性能。
*   **Performance**: 在单机环境下，处理全 A 股 11 年（2015-2025）的5分钟级行情数据（约 5 亿行），计算含高阶矩（Skew/Kurt）的复杂因子在内的12个因子仅耗时 **5 分钟**。

### 2. Factor Compiler & Symbolic Expression
*   支持 **Symbolic Expression** 与 **Python Callable** 双模定义。
*   基于 Python `ast` 模块解析因子表达式，自动构建 Polars 表达式树。
*   实现了 **Common Subexpression Elimination (CSE)**，自动复用中间计算结果，避免算子冗余计算。

### 3. FactorVAE Workflow & Tensor Engineering (深度学习工程化)
*   **Sliding Window Tensor Generator**: 设计了高效的滑动窗口生成器，将截面因子自动重构为符合 FactorVAE 输入要求的 **3D 张量** `[N_Stock, N_Feature, N_SeqLen]`，精准捕捉时序特征。
*   **Dataset Materialization**: 采用**数据集物化**策略，预计算并序列化张量数据。使 PyTorch `DataLoader` 只需进行索引查询，完美支持多进程并行加载，大幅提升 GPU 利用率。

### 4. Lakehouse Architecture (数据湖仓)
*   基于 **Hive Partitioning** (`category/trade_date`) 设计 L1 (原始行情) ，L2 (因子) ，L3（深度学习模型输入特征）的分层存储架构。
*   利用 **Parquet** 列式存储优势，优化 I/O 吞吐。

## 💻 Code Examples

### 1. 符号表达式定义因子
系统允许通过字符串公式定义因子，编译器会自动解析依赖并优化计算图：

```python
from config.factor_registry import register, FactorDef

# 定义一个动量因子：(收盘价 / 20天前收盘价) 的对数
register(FactorDef(
    name="lnret_20d", 
    category="momentum", 
    expr="sub(ln(close), ln(delay(close, 20)))"  # DSL 字符串
))

# 定义一个复杂的高频波动率因子
register(FactorDef(
    name="rvol_5m", 
    category="volatility", 
    expr="intraday_std(pct_chg(close, 1))",  # 调用日内聚合算子
    source_freq=DataFrequency.MINUTE
))
```

### 2. 构建3D张量 (Feature Materialization)
通过 `TSDatasetH` 引擎将长表格式的 L3 特征自动重构为符合深度学习要求的 **3D 张量**，并物化为 HDF5 格式以优化训练 I/O：

```python
# FactorVAE/model/make_cross_section_dataset.py 核心逻辑摘要

# 1. 使用 Polars 高速读取 L3 特征并转为 Pandas (适配深度学习 Dataset)
df_pandas = lf_final.collect().to_pandas().set_index(['datetime', 'instrument'])

# 2. 构建 3D 张量生成器 (TSDatasetH)
# 该步骤会自动处理历史回看窗口，生成形如 [N_Stocks, Seq_Len, N_Features] 的张量
dataset = TSDatasetH(
    df_pandas, 
    step_len=m_cfg.SEQ_LEN,  # 回看窗口长度 (如 30天)
    fillna_type='ffill'
)

# 3. 按日期截面 (Cross-Section) 物化为 HDF5
with h5py.File("materialized_data.h5", 'w') as f:
    for date in sorted_dates:
        indices = sampler.get_indices_by_date(date)
        data_3d, _ = dataset[indices]  # 获得当天所有股票的 3D 时间序列特征
        
        grp = f.create_group(str(date))
        grp.create_dataset("data", data=data_3d, compression="gzip")
```

## 📂 Project Structure

```text
/
|-- config/             # 因子注册表、数据目录配置
|-- engines/            # 核心计算引擎
|   |-- compiler.py     # 因子编译器与符号表达式解析
|   |-- compute_engine.py # DuckDB + Polars 混合调度
|   |-- dataset_engine.py # 深度学习 ETL 管道
|-- operators/          # 算子库 (原子化/向量化)
|   |-- signal_operators.py # 时序/日内算子
|   |-- process_operators.py # 中性化/去极值/填充/标准化算子
|-- FactorVAE/          # 模型实现 (PyTorch)
|-- scripts/            # 自动化脚本 (Build Dataset, Update Factors)
|-- data/               # Lakehouse 数据目录 (Git Ignored)
```

## 📊 Model Performance

基于本项目构建的 Pipeline 和 FactorVAE 模型，在 A 股市场进行了严格的样本外测试：

*   **Training Set**: 2015 - 2020
*   **Gap/Validation**: 2021
*   **Test Set (Out-of-Sample)**: 2022 - 2025
*   **Metrics**:
    *   **Rank IC**: `11.97%` (End-to-end signal)
    *   **IC IR**: `1.6242`

> *Note: 东方证券因子选股系列之一〇三：DFQ-FactorVAE：融合变分自编码器和概率动态因子模型的alpha预测方案 中，模型的 Rank IC 为 15.13%，IC_IR为1.38（用到了Level2数据）。*

## ⚡ Quick Start

### Environment Setup:
```bash
pip install polars duckdb torch 

### Update Feature Pool (L2):
```bash
# 计算动量因子，使用 Polars 引擎
python scripts/update_l2_feature_pool.py --category momentum --asset stock
```

### Build Model Dataset (ETL):
```bash
# 运行自动化 ETL，生成张量
python scripts/build_model_dataset.py --model FactorVAE --start 2023 --end 2024
```

---

## 📝 About
本项目是个人尝试复现FactorVAE模型选股的全流程实践总结。重点在于探索如何利用现代数据栈(Polars/DuckDB) 解决量化场景下的特征工程问题，并实现深度学习模型的工业化落地。项目经过多次迭代，目前有些功能还未适配最新架构。
