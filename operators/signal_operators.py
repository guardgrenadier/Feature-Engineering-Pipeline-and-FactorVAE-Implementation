import polars as pl
from typing import Union, List, Any
from operators.base import register_op, get_global_group_key
from config import settings

DATE_KEY = settings.DATE_COL

# --- Element operators ---
@register_op('element')
def add(x, y): return x + y

@register_op('element')
def div(x, y): return x / y 

@register_op('element')
def sub(x, y): return x - y

@register_op('element')
def mul(x, y): return x * y
@register_op('element')
def max(x: pl.Expr, y: pl.Expr) -> pl.Expr: return pl.max_horizontal(x, y)

@register_op('element')
def min(x: pl.Expr, y: pl.Expr) -> pl.Expr: return pl.min_horizontal(x, y)

@register_op('element')
def ln(x: pl.Expr) -> pl.Expr: return x.log()

@register_op('element')
def abs(x: pl.Expr) -> pl.Expr: return x.abs()

@register_op('element')
def sqrt(x: pl.Expr) -> pl.Expr: return pl.when(x > 0).then(x.sqrt()).otherwise(0)

@register_op('element')
def power(x: pl.Expr, d: int) -> pl.Expr: return x.pow(d)

@register_op('element')
def sign(x: pl.Expr) -> pl.Expr: return x.sign()

@register_op('element')
def clip(x: pl.Expr, lower: Any, upper: Any) -> pl.Expr:
    return x.clip(lower, upper)

@register_op('element')
def winner(x: pl.Expr, y: pl.Expr) -> pl.Expr: 
    return pl.when(x > y).then(1).otherwise(0)

@register_op('element')
def loser(x: pl.Expr, y: pl.Expr) -> pl.Expr: 
    return pl.when(x < y).then(1).otherwise(0)

@register_op('element')
def fill_nan(x: pl.Expr, value: Any = None) -> pl.Expr:
    return x.fill_nan(value)

@register_op('element')
def fill_null(x: pl.Expr, value: Any = None) -> pl.Expr:
    return x.fill_null(value)

@register_op('element')
def replace_inf(x: pl.Expr, value: Any = None) -> pl.Expr:
    return pl.when(x.is_infinite()).then(value).otherwise(x)

@register_op('element')
def replace_nan(x: pl.Expr, value: Any = None) -> pl.Expr:
    return pl.when(x.is_infinite()).then(value).otherwise(x).fill_nan(None)

# --- Aggregation Window operators ---
@register_op('window')
def mean(x: pl.Expr, over: Union[str, List[str]] = DATE_KEY) -> pl.Expr:
    return x.mean().over(over)

@register_op('window')
def cs_median(x: pl.Expr, industry: pl.Expr = None) -> pl.Expr:
    if industry:
        group_keys = [DATE_KEY, industry]
    else:
        group_keys = [DATE_KEY]
    return x.median().over(group_keys)

@register_op('window')
def std(x: pl.Expr, over: Union[str, List[str]] = DATE_KEY) -> pl.Expr:
    return x.std().over(over)

@register_op('window')
def sum(x: pl.Expr, over: Union[str, List[str]] = DATE_KEY) -> pl.Expr:
    return x.sum().over(over)

@register_op('window')
def count(x: pl.Expr, over: Union[str, List[str]] = DATE_KEY) -> pl.Expr:
    return x.count().over(over)

@register_op('window')
def quantile_val(x: pl.Expr, q: float, over: Union[str, List[str]] = DATE_KEY) -> pl.Expr:
    return x.quantile(float(q)).over(over)

@register_op('window')
def cs_quantile(x: pl.Expr, q: float, industry: pl.Expr = None) -> pl.Expr:
    if industry:
        group_keys = [DATE_KEY, industry]
    else:
        group_keys = [DATE_KEY]
    return x.quantile(float(q)).over(group_keys)


# --- Window operators (Barriers) ---
@register_op('window')
def pct_chg(x: pl.Expr, d): 
    return x.pct_change(d).over(get_global_group_key())

@register_op('window')
def delay(x: pl.Expr, d):
    return x.shift(int(d)).over(get_global_group_key())

@register_op('window')
def ts_mean(x: pl.Expr, d):
    return x.fill_null(strategy='forward').rolling_mean(int(d)).over(get_global_group_key())

@register_op('window')
def ts_std(x: pl.Expr, d):
    return x.rolling_std(int(d)).over(get_global_group_key())

@register_op('window')
def ts_sum(x: pl.Expr, d: int) -> pl.Expr:
    return x.rolling_sum(window_size=d).over(get_global_group_key())

@register_op('window')
def ts_rank(x: pl.Expr, d: int) -> pl.Expr:
    return (x.rolling_rank(window_size=d).over(get_global_group_key()) - 1) / (int(d) - 1)

@register_op('window')
def ts_max(x: pl.Expr, d: int) -> pl.Expr:
    return x.rolling_max(window_size=d).over(get_global_group_key())

@register_op('window')
def ts_min(x: pl.Expr, d: int) -> pl.Expr:
    return x.rolling_min(window_size=d).over(get_global_group_key())

@register_op('window')
def cs_rank(col: pl.Expr, ind_level: pl.Expr = None) -> pl.Expr:
    """
    截面均值填充
    field: '0' (全市场), '1' (一级行业), '2' (二级行业)
    """
    if ind_level is not None:
        group_keys = [DATE_KEY, ind_level]
    else:
        group_keys = [DATE_KEY]
    
    return col.rank().over(group_keys) / col.count().over(group_keys)


# --- Intraday Aggregation Operators (Minute to Daily) ---
def _get_intraday_group_key():
    """Returns grouping key for intraday aggregation: [date, stock_id]"""
    return [DATE_KEY, get_global_group_key()]

@register_op('window')
def intraday_delay(x: pl.Expr, n: int) -> pl.Expr: 
    return x.shift(n).over(_get_intraday_group_key())

@register_op('window')
def intraday_head(x: pl.Expr, n: int) -> pl.Expr:
    return x.head(n).last().over(_get_intraday_group_key())

@register_op('window')
def intraday_tail(x: pl.Expr, n: int) -> pl.Expr:
    return x.tail(n).first().over(_get_intraday_group_key())

@register_op('window')
def intraday_sum(x: pl.Expr) -> pl.Expr:
    """Sum over intraday bars (per stock per day)"""
    return x.sum().over(_get_intraday_group_key())

@register_op('window')
def intraday_mean(x: pl.Expr) -> pl.Expr:
    """Mean over intraday bars (per stock per day)"""
    return x.mean().over(_get_intraday_group_key())

@register_op('window')
def intraday_std(x: pl.Expr) -> pl.Expr:
    """Standard deviation over intraday bars (per stock per day)"""
    return x.std().over(_get_intraday_group_key())

@register_op('window')
def intraday_first(x: pl.Expr) -> pl.Expr:
    """First value of intraday bars (per stock per day)"""
    return x.first().over(_get_intraday_group_key())

@register_op('window')
def intraday_last(x: pl.Expr) -> pl.Expr:
    """Last value of intraday bars (per stock per day)"""
    return x.last().over(_get_intraday_group_key())

@register_op('window')
def intraday_max(x: pl.Expr) -> pl.Expr:
    """Maximum over intraday bars (per stock per day)"""
    return x.max().over(_get_intraday_group_key())

@register_op('window')
def intraday_min(x: pl.Expr) -> pl.Expr:
    """Minimum over intraday bars (per stock per day)"""
    return x.min().over(_get_intraday_group_key())

@register_op('window')
def intraday_skew(x: pl.Expr) -> pl.Expr:
    """Skewness over intraday bars (per stock per day)"""
    return x.skew().over(_get_intraday_group_key())

@register_op('window')
def intraday_kurt(x: pl.Expr) -> pl.Expr:
    """Kurtosis over intraday bars (per stock per day)"""
    return x.kurtosis().over(_get_intraday_group_key())

@register_op('window')
def intraday_corr(x: pl.Expr, y: pl.Expr) -> pl.Expr:
    """Correlation between two series over intraday bars (per stock per day)"""
    return pl.corr(x, y).over(_get_intraday_group_key())

@register_op('window')
def intraday_quantile(x: pl.Expr, q: float) -> pl.Expr:
    """Quantile over intraday bars (per stock per day)"""
    return x.quantile(float(q)).over(_get_intraday_group_key())

@register_op('window')
def intraday_count(x: pl.Expr) -> pl.Expr:
    """Count of non-null values over intraday bars (per stock per day)"""
    return x.count().over(_get_intraday_group_key())


