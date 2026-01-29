import polars as pl
from operators.base import register_op, get_global_group_key
from operators.signal_operators import (
    DATE_KEY, mean, cs_median, std, sum, count, quantile_val, cs_quantile,
    abs, clip, fill_nan, fill_null, replace_inf, replace_nan
)

# ==========================================
# 1. 注册算子 (Exposed Operators)
# 这些是 Compiler 能识别的函数，现在采用“算子即编译器”的组合式设计
# ==========================================

# --- Step 1: Winsorize (去极值) ---

@register_op('window')
def mad(col: pl.Expr, k: float = 5.0) -> pl.Expr:
    """
    MAD 去极值: 将数据限制在 [med - k*MAD, med + k*MAD] 范围内
    """
    c = replace_nan(col)
    med = cs_median(c)
    abs_diff = (c - med).abs()
    mad_val = cs_median(abs_diff)
    
    # 1.4826 是正态分布一致性常数
    threshold = mad_val * 1.4826 * float(k)
    return clip(c, med - threshold, med + threshold)

@register_op('window')
def quantile(col: pl.Expr, lower: float = 0.01, upper: float = 0.99) -> pl.Expr:
    """
    分位数去极值: 将数据限制在 [lower_quantile, upper_quantile] 范围内
    """
    c = replace_nan(col)
    lower_bound = cs_quantile(c, float(lower))
    upper_bound = cs_quantile(c, float(upper))
    return clip(c, lower_bound, upper_bound)


# --- Step 2: Impute (填充) ---

@register_op('window')
def ffill(col: pl.Expr, limit: int = None) -> pl.Expr:
    """时序前向填充"""
    limit_val = int(limit) if limit is not None else None
    c = pl.when(col.is_infinite()).then(None).otherwise(col).fill_nan(None)
    return c.fill_null(strategy='forward', limit=limit_val).over(get_global_group_key())

@register_op('window')
def bfill(col: pl.Expr, limit: int = None) -> pl.Expr:
    """时序后向填充"""
    limit_val = int(limit) if limit is not None else None
    c = pl.when(col.is_infinite()).then(None).otherwise(col).fill_nan(None)
    return c.fill_null(strategy='backward', limit=limit_val).over(get_global_group_key())

@register_op('element')
def fill_constant(col: pl.Expr, value: float = 0.0) -> pl.Expr:
    """常数填充"""
    return fill_null(fill_nan(replace_inf(col)), float(value))

@register_op('window')
def fill_cs_mean(col: pl.Expr, industry: pl.Expr = None) -> pl.Expr:
    """截面均值填充"""
    over = [DATE_KEY]
    if industry is not None:
        over.append(industry)
    
    # 计算行业或截面均值 (均值计算本身会忽略 Null)
    m = mean(replace_inf(col), over=over)
    return fill_null(fill_nan(col), m)


# --- Step 3: Neutralize (中性化) ---

@register_op('window')
def neutralize(col: pl.Expr, market_value: pl.Expr = None, industry: pl.Expr = None) -> pl.Expr:
    """
    行业+市值中性化
    逻辑：
    1. 计算行业去均值后的 y (col) 和 x (market_value)
    2. 计算 y_demean 对 x_demean 的回归残差
    """
    over = [DATE_KEY]
    if industry is not None:
        over.append(industry)
    
    # 1. 行业去均值
    y = replace_nan(col)
    y_demean = y - mean(y, over=over)
    
    # 如果没有市值，则只做行业中性化 (即行业去均值)
    if market_value is None:
        return y_demean
    
    # 2. 市值回归中性化
    x = replace_nan(market_value)
    x_demean = x - mean(x, over=over)
    
    # beta = sum(y_demean * x_demean) / sum(x_demean^2)
    # 注意：回归是在截面（当日）完成的
    numerator = sum(y_demean * x_demean, over=[DATE_KEY])
    denominator = sum(x_demean * x_demean, over=[DATE_KEY])
    
    beta = numerator / denominator
    return y_demean - beta * x_demean

@register_op('window')
def op_demean(col: pl.Expr, industry: pl.Expr = None) -> pl.Expr:
    over = [DATE_KEY]
    if industry is not None:
        over.append(industry)
    return replace_inf(col) - mean(replace_inf(col), over=over)

@register_op('window')
def op_neutralize_beta(y_demean: pl.Expr, x_demean: pl.Expr) -> pl.Expr:
    num = (y_demean * x_demean).sum().over([DATE_KEY])
    den = (x_demean * x_demean).sum().over([DATE_KEY])
    return num / (den + 1e-12)

@register_op('element')
def op_neutralize_resid(y_demean: pl.Expr, x_demean: pl.Expr, beta: pl.Expr) -> pl.Expr:
    return y_demean - beta * x_demean

# --- Step 4: Standardize (标准化) ---

@register_op('window')
def cs_zscore(col: pl.Expr) -> pl.Expr:
    """截面 Z-Score"""
    c = replace_inf(col)
    mu = mean(c)
    sigma = std(c)
    return (col - mu) / (sigma + 1e-12)

@register_op('window')
def ts_zscore(col: pl.Expr, window: int = None) -> pl.Expr:
    """时序 Z-Score"""
    c = replace_inf(col)
    if window is None:
        # 全历史滚动
        mu = c.rolling_mean(window_size=10000, min_periods=5).over(get_global_group_key())
        sigma = c.rolling_std(window_size=10000, min_periods=5).over(get_global_group_key())
    else:
        # 固定窗口滚动
        w = int(window)
        mu = c.rolling_mean(window_size=w).over(get_global_group_key())
        sigma = c.rolling_std(window_size=w).over(get_global_group_key())
        
    return (col - mu) / (sigma + 1e-12)