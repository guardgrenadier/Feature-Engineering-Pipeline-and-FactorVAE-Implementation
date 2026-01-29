# engines/operators.py
import polars as pl
import config as cfg
import pandas as pd
import numpy as np

# --- 分区键定义 ---
TS_PARTITION_KEY = cfg.STOCK_COL 
#CS_PARTITION_KEY = [cfg.DATE_COL, "l2_code"] # 硬编码弃用

# --- 基础一元/二元算子 (无分区) ---
#
def add(x: pl.Expr, y: pl.Expr) -> pl.Expr: return x + y
def sub(x: pl.Expr, y: pl.Expr) -> pl.Expr: return x - y
def mul(x: pl.Expr, y: pl.Expr) -> pl.Expr: return x * y
def div(x: pl.Expr, y: pl.Expr) -> pl.Expr: return x / (y + 1e-12)
def max(x: pl.Expr, y: pl.Expr) -> pl.Expr: return pl.max_horizontal(x, y)
def min(x: pl.Expr, y: pl.Expr) -> pl.Expr: return pl.min_horizontal(x, y)
def ln(x: pl.Expr) -> pl.Expr: return x.log()
def abs(x: pl.Expr) -> pl.Expr: return x.abs()
def sqrt(x: pl.Expr) -> pl.Expr: return pl.when(x > 0).then(x.sqrt()).otherwise(0)
def power(x: pl.Expr, d: int) -> pl.Expr: return x.pow(d)
def sign(x: pl.Expr) -> pl.Expr: return x.sign()
def winner(x: pl.Expr, y: pl.Expr) -> pl.Expr: return pl.when(x > y).then(1).otherwise(0)
def loser(x: pl.Expr, y: pl.Expr) -> pl.Expr: return pl.when(x < y).then(1).otherwise(0)


# --- 时序(TS)算子 (硬编码 .over(stock_code)) ---
#
def delay(x: pl.Expr, d: int) -> pl.Expr:
    return x.shift(n=d).over(TS_PARTITION_KEY)

def ts_mean(x: pl.Expr, d: int) -> pl.Expr:
    return x.fill_null(strategy='forward').rolling_mean(window_size=d).over(TS_PARTITION_KEY) # 显式ffill，后续可考虑用算子替代 

def ts_sum(x: pl.Expr, d: int) -> pl.Expr:
    return x.rolling_sum(window_size=d).over(TS_PARTITION_KEY)

def ts_std(x: pl.Expr, d: int) -> pl.Expr:
    return x.rolling_std(window_size=d).over(TS_PARTITION_KEY)

def ts_rank(x: pl.Expr, d: int) -> pl.Expr:
    return (x.rolling_rank(window_size=d).over(TS_PARTITION_KEY) - 1) / (d - 1)

def ts_max(x: pl.Expr, d: int) -> pl.Expr:
    return x.rolling_max(window_size=d).over(TS_PARTITION_KEY)

def ts_min(x: pl.Expr, d: int) -> pl.Expr:
    return x.rolling_min(window_size=d).over(TS_PARTITION_KEY)


# --- 截面(CS)算子 ---
#
def cs_rank(col: pl.Expr, ind_level: pl.Expr = None) -> pl.Expr:
    """
    截面均值填充
    field: '0' (全市场), '1' (一级行业), '2' (二级行业)
    """
    if ind_level is not None:
        group_keys = [cfg.DATE_COL, ind_level]
    else:
        group_keys = [cfg.DATE_COL]
    
    return col.rank().over(group_keys) / col.count().over(group_keys)
'''
def industry_mean(x: pl.Expr) -> pl.Expr:
    return x.mean().over(CS_PARTITION_KEY)

def industry_rank(x: pl.Expr) -> pl.Expr:
    return x.rank().over(CS_PARTITION_KEY) / pl.count().over(CS_PARTITION_KEY)

def industry_zscore(x: pl.Expr) -> pl.Expr:
    mean = x.mean().over(CS_PARTITION_KEY)
    std = x.std().over(CS_PARTITION_KEY)
    return (x - mean) / (std + 1e-12)

# L3 指数库 可能需要的市场 CS 算子
def market_mean(x: pl.Expr) -> pl.Expr:
    # 假设指数库中的 CS 分区只有日期
    return x.mean().over(CS_PARTITION_KEY)
'''


# --- 自定义特征算子 ---
def tr(high: pl.Expr, low: pl.Expr, close: pl.Expr) -> pl.Expr:
    """计算真实波幅 TR"""
    prev_close = delay(close, 1)
    range1 = high - low
    range2 = (high - prev_close).abs()
    range3 = (low - prev_close).abs()
    return pl.max_horizontal(range1, range2, range3)

# --- 复杂算子 (如 touchup, 已包含时序/截面逻辑) ---
#
CHINEXT_RULE_CHANGE_DATE_MS = pd.Timestamp('2020-08-24').value // 1_000_000

def touchup(pre_close: pl.Expr, high: pl.Expr, code: pl.Expr, st: pl.Expr, trade_date: pl.Expr) -> pl.Expr:
    """
    根据A股各板块涨停规则进行判断
    - 主板：10%，ST股5%
    - 创业板(300/301开头)/科创板(688开头)：20%；ST股在2020/8/24前为5%，之后为20%
    - 北交所(.BJ结尾)：30%
    - 不应pct_chg，而是基于pre_close精确计算涨停价并四舍五入
    - 使用high与涨停价比较
    """
    # 显式地将pl.Datetime类型的日期列转换为毫秒级时间戳，以保证比较的正确性
    trade_date_ms = trade_date.dt.timestamp(time_unit="ms")
    # 显式地将pl.Catgorical类型的股票代码列转换为str
    code_str = code.cast(pl.String)
    # 计算不同板块的涨停价阈值
    limit_up_price = (
        pl.when(code_str.str.ends_with(".BJ")).then(pre_close * 1.3)
        .when(code_str.str.starts_with("688")).then(pre_close * 1.2)
        .when(code_str.str.starts_with("300") | code_str.str.starts_with("301")).then(
            pl.when(st == 1)
            .then(
                pl.when(trade_date_ms < CHINEXT_RULE_CHANGE_DATE_MS)
                .then(pre_close * 1.05)
                .otherwise(pre_close * 1.2)
            )
            .otherwise(pre_close * 1.2)
        )
        .when(st == 1).then(pre_close * 1.05)
        .otherwise(pre_close * 1.1)
    ).round(2) # 四舍五入到两位小数

    # 判断最高价是否达到或超过涨停价
    return (high >= limit_up_price).cast(pl.Int8)

def touchdown(pre_close: pl.Expr, low: pl.Expr, code: pl.Expr, st: pl.Expr, trade_date: pl.Expr) -> pl.Expr:
    """
    根据A股各板块跌停规则进行判断
    - 主板：-10%，ST股-5%
    - 创业板(300/301开头)/科创板(688开头)：-20%；ST股在2020/8/24前为-5%，之后为-20%
    - 北交所(.BJ结尾)：-30%
    - 不再使用pct_chg，而是基于pre_close精确计算跌停价并四舍五入
    - 使用low与跌停价比较
    """
    # 显式地将pl.Datetime类型的日期列转换为毫秒级时间戳，以保证比较的正确性
    trade_date_ms = trade_date.dt.timestamp(time_unit="ms")
    # 显式地将pl.Catgorical类型的股票代码列转换为str
    code_str = code.cast(pl.String)
    # 计算不同板块的跌停价阈值
    limit_down_price = (
        pl.when(code_str.str.ends_with(".BJ")).then(pre_close * 0.7)
        .when(code_str.str.starts_with("688")).then(pre_close * 0.8)
        .when(code_str.str.starts_with("300") | code_str.str.starts_with("301")).then(
            pl.when(st == 1)
            .then(
                pl.when(trade_date_ms < CHINEXT_RULE_CHANGE_DATE_MS)
                .then(pre_close * 0.95)
                .otherwise(pre_close * 0.8)
            )
            .otherwise(pre_close * 0.8)
        )
        .when(st == 1).then(pre_close * 0.95)
        .otherwise(pre_close * 0.9)
    ).round(2) # 四舍五入到两位小数

    # 判断最低价是否达到或低于跌停价
    return (low <= limit_down_price).cast(pl.Int8)


# --- 特征处理算子 ---
#
# step1: winsorize
def _mad_numpy(s: pl.Series, k: float) -> pl.Series:
    """Numpy 实现的高性能 MAD 计算函数"""
    arr = s.to_numpy()
    med = np.nanmedian(arr)  # 自动处理 NaN (使用 nanmedian)
    if np.isnan(med):
        return s # 全是 NaN 的情况
        
    abs_diff = np.abs(arr - med)
    mad_val = np.nanmedian(abs_diff)
    threshold = mad_val * 1.4826 * k  # 1.4826 是正态分布一致性常数
    lower = med - threshold
    upper = med + threshold
    clipped = np.clip(arr, lower, upper)# 执行 clip
    return pl.Series(clipped, dtype=pl.Float64).fill_nan(None)

def mad(col: pl.Expr, k: float = 5.0) -> pl.Expr:
    """
    MAD 去极值 (优化版)
    逻辑：使用 map_batches 将分组数据传给 numpy 处理。
    这避免了 Polars 查询计划中 'Window inside Window' 的嵌套错误，
    并且利用 Numpy 避免了 median 的重复计算。
    """
    return col.replace(float("inf"), None).map_batches(
        lambda s: _mad_numpy(s, k),
        return_dtype=pl.Float64
    ).over(cfg.DATE_COL) # 指定分组键，Polars 会将每个组的数据传给 _mad_numpy

def quantile(col: pl.Expr, lower: float = 0.01, upper: float = 0.99) -> pl.Expr:
    """
    分位数去极值 [lower, upper] 
    """
    lower_bound = col.replace(float("inf"), None).fill_nan(None).quantile(lower).over(cfg.DATE_COL)
    upper_bound = col.replace(float("inf"), None).fill_nan(None).quantile(upper).over(cfg.DATE_COL)
    return col.clip(lower_bound, upper_bound)

# step2: impute
def ffill(col: pl.Expr, limit: int = None) -> pl.Expr:
    """
    时序前向填充 (Forward Fill)
    .forward_fill() / .fill_null(strategy='forward')
    """
    if limit is None:
        return col.replace(float("inf"), None).fill_nan(None).fill_null(strategy='forward').over(cfg.STOCK_COL)
    else:
        return col.replace(float("inf"), None).fill_nan(None).fill_null(strategy='forward', limit=limit).over(cfg.STOCK_COL)

def bfill(col: pl.Expr, limit: int = None) -> pl.Expr:
    """
    时序后向填充 (Backward Fill)
    """
    if limit is None:
        return col.replace(float("inf"), None).fill_nan(None).fill_null(strategy='backward').over(cfg.STOCK_COL)
    else:
        return col.replace(float("inf"), None).fill_nan(None).fill_null(strategy='backward', limit=limit).over(cfg.STOCK_COL)

def fill_constant(col: pl.Expr, value: float = 0.0) -> pl.Expr:
    """
    常数填充
    """
    return col.replace(float("inf"), None).fill_nan(None).fill_null(value).fill_nan(value)

def fill_cs_mean(col: pl.Expr, ind_level: pl.Expr = None) -> pl.Expr:
    """
    截面均值填充
    field: '0' (全市场), '1' (一级行业), '2' (二级行业)
    """
    if ind_level is not None:
        group_keys = [cfg.DATE_COL, ind_level]
    else:
        group_keys = [cfg.DATE_COL]
    
    return col.replace(float("inf"), None).fill_nan(None).fill_null(col.mean().over(group_keys))

# step3: neutralize
def _neutralize_batch_polars(s: pl.Series, ind_col_name: str) -> pl.Series:
    """
    使用 Polars Eager 模式在 Batch 内部计算中性化。
    输入 s 是一个 struct Series，包含 y, x, (可选 ind)。
    """
    df_batch = s.struct.unnest()  # 1. 将 Struct Series 转换为 Eager DataFrame
    # 2. 定义计算逻辑 (使用纯 Polars 表达式)
    # --- 步骤 A: 行业去均值 (Industry Demean) ---
    if ind_col_name is not None:
        # 在这个小 DataFrame 内部按行业分组去均值
        df_batch = df_batch.with_columns([
            (pl.col("y") - pl.col("y").mean().over(ind_col_name)).alias("y_demean"),
            (pl.col("x") - pl.col("x").mean().over(ind_col_name)).alias("x_demean")
        ])
    else:
        # 无行业，直接去全市场均值
        df_batch = df_batch.with_columns([
            (pl.col("y") - pl.col("y").mean()).alias("y_demean"),
            (pl.col("x") - pl.col("x").mean()).alias("x_demean")
        ])
    # --- 步骤 B: 计算全局 Beta (Market Value Neutralization) ---
    # 公式: beta = sum(y_demean * x_demean) / sum(x_demean^2)
    yd = df_batch["y_demean"]
    xd = df_batch["x_demean"]
    # 处理空值：Polars 的算术运算自动传播 null，sum(ignore_nulls=True)
    numerator = (yd * xd).sum()
    denominator = (xd * xd).sum()
    # 防止除零
    if denominator == 0 or denominator is None:
        return pl.Series(values=[None]*len(df_batch), dtype=pl.Float64)
    beta = numerator / denominator
    # --- 步骤 C: 计算残差 ---
    # resid = y_demean - beta * x_demean
    resid = yd - beta * xd
    return resid

def neutralize(col: pl.Expr, market_value: pl.Expr = None, industry: pl.Expr = None) -> pl.Expr:
    """
    行业+市值中性化 (纯 Polars 优化版)
    逻辑：
    1. 外部按 Date 分组，切断计算图依赖。
    2. 内部使用 Polars Eager API 进行行业去均值和回归。
    """
    # 情况 1: 仅去均值 (无市值)
    if market_value is None:
        group_keys = [cfg.DATE_COL]
        if industry is not None:
            group_keys.append(industry)
        return col - col.mean().over(group_keys)
    # 准备传入的数据包
    struct_cols = [
        col.alias("y"), 
        market_value.alias("x")
    ]
    # 情况 2: 行业 + 市值回归
    ind_name = None
    if industry is not None:
        struct_cols.append(industry.alias("ind_code"))  # 给行业列起个固定的名字以便函数内部引用
        ind_name = "ind_code"
    # 调用 map_batches
    return pl.struct(struct_cols).map_batches(
        lambda s: _neutralize_batch_polars(s, ind_name),
        return_dtype=pl.Float64
    ).over(cfg.DATE_COL) # <--- 关键：外部只按日期分组

# step4: standardize
def cs_zscore(col: pl.Expr) -> pl.Expr:
    """
    截面 Z-Score 标准化 (x - mean) / std
    """
    mu = col.fill_nan(None).mean().over(cfg.DATE_COL)
    sigma = col.fill_nan(None).std().over(cfg.DATE_COL)
    
    return (col - mu) / (sigma + 1e-12)

def ts_zscore(col: pl.Expr, window: int = None) -> pl.Expr:
    """
    单资产时序 Z-Score 标准化
    """
    if window is None: # 避免未来函数
        mu = col.rolling_mean(window_size=9999, min_samples=5).over(cfg.STOCK_COL)
        sigma = col.rolling_std(window_size=9999, min_samples=5).over(cfg.STOCK_COL)
    else:
        # 滚动窗口
        mu = col.rolling_mean(window_size=window).over(cfg.STOCK_COL)
        sigma = col.rolling_std(window_size=window).over(cfg.STOCK_COL)
        
    return (col - mu) / (sigma + 1e-12)


# --- 统一算子字典 ---
OPERATOR_MAP = {
    # 基础
    'add': add, 'sub': sub, 'mul': mul, 'div': div, 'max': max, 'min': min,
    'ln': ln, 'abs': abs, 'sqrt': sqrt, 'power': power,
    'winner': winner, 'loser': loser, 'sign': sign,
    
    # 时序(TS)
    'delay': delay,
    'ts_mean': ts_mean,
    'ts_sum': ts_sum,
    'ts_std': ts_std,
    'ts_rank': ts_rank,
    'ts_max': ts_max,
    'ts_min': ts_min,
    
    
    # 截面(CS)
    'cs_rank': cs_rank,
    '''
    'industry_mean': industry_mean,
    'industry_rank': industry_rank,
    'industry_zscore': industry_zscore,
    'market_mean': market_mean,
    '''

    # 复杂逐行
    'tr': tr,
    'touchup': touchup,
    'touchdown': touchdown,

    ## 特征处理
    'mad': mad,
    'quantile': quantile,
    'ffill': ffill,
    'bfill': bfill,
    'fill_constant': fill_constant,
    'fill_cs_mean': fill_cs_mean,
    'neutralize': neutralize,
    'cs_zscore': cs_zscore,
    'ts_zscore': ts_zscore,
}

