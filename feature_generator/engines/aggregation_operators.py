import polars as pl
import numpy as np
import config as cfg


# --- 辅助函数(列逐项操作而非聚合) ---
def add(x: pl.Expr, y: pl.Expr) -> pl.Expr:
    return x + y

def sub(x: pl.Expr, y: pl.Expr) -> pl.Expr:
    return x - y

def mul(x: pl.Expr, y: pl.Expr) -> pl.Expr:
    # Polars的乘法已经很安全，这里无需复杂的保护
    return x * y

def div(x: pl.Expr, y: pl.Expr) -> pl.Expr:
    # 受保护的除法，防止除以零
    return x / (y + 1e-12)

def sign(x: pl.Expr) -> pl.Expr:
    return x.sign()

def log_return(x: pl.Expr) -> pl.Expr:
    """计算对数收益率 (内部使用)"""
    return x.log().diff()

def ln(x: pl.Expr) -> pl.Expr:
    """受保护的自然对数"""
    return x.log()

def pct_chg(x: pl.Expr) -> pl.Expr:
    """计算分钟百分比收益率"""
    return x.pct_change()

def sqrt(x: pl.Expr) -> pl.Expr:
    return pl.when(x > 0).then(x.sqrt()).otherwise(0)

def power(x: pl.Expr, d: int) -> pl.Expr:
    return x.pow(d)

def delay(x: pl.Expr, d: int) -> pl.Expr:
    return x.shift(d)


# 计算pct_chg（第一行为open/close-1）
def minute_pct_chg(open: pl.Expr, close: pl.Expr) -> pl.Expr:
    """
    【新增核心辅助算子】
    计算分钟收益率，但对每日的第一个bar进行特殊处理。
    - 第一个bar的收益率: (close / open) - 1 # 开盘竞价bar
    - 其他bar的收益率: (close_t / close_{t-1}) - 1 (即常规pct_chg)
    """
    # 表达式: pl.int_range(0, pl.count()) 会在每个分组内生成 0, 1, 2, ... 的序列
    is_first_bar = pl.int_range(0, pl.count()) == 0
    
    # 使用 when-then-otherwise 实现条件逻辑
    return pl.when(is_first_bar).then(
        (close / open) - 1
    ).otherwise(
        close.pct_change()
    )


# --- 基础聚合算子 (包装Polars内置函数) ---
def agg_sum(x: pl.Expr) -> pl.Expr: return x.sum()
def agg_max(x: pl.Expr) -> pl.Expr: return x.max()
def agg_min(x: pl.Expr) -> pl.Expr: return x.min()
def agg_first(x: pl.Expr) -> pl.Expr: return x.first()
def agg_last(x: pl.Expr) -> pl.Expr: return x.last()
def agg_std(x: pl.Expr) -> pl.Expr: return x.std()
def agg_skew(x: pl.Expr) -> pl.Expr: return x.skew()
def agg_kurt(x: pl.Expr) -> pl.Expr: return x.kurtosis()


# --- 复杂自定义聚合算子 ---
def agg_vwap(high: pl.Expr, low: pl.Expr, close: pl.Expr, vol: pl.Expr) -> pl.Expr:
    """计算 VWAP, price_minute = (high + low + close) / 3"""
    typical_price = (high + low + close) / 3
    return pl.when(vol.sum() > 0).then(
        (typical_price * vol).sum() / (vol.sum() + 1e-12)
        ).otherwise(None)

def agg_twap(high: pl.Expr, low: pl.Expr, close: pl.Expr) -> pl.Expr:
    """计算 TWAP, price_minute = (high + low + close) / 3"""
    typical_price = (high + low + close) / 3
    return typical_price.mean()

def agg_ovpct(vol: pl.Expr) -> pl.Expr:
    """计算开盘时段成交量占比 (OVCPT)"""
    # 检查当天是否有足够的bar来计算
    n_bars = cfg.N_BARS
    has_enough_data = pl.count() >= n_bars
    # 计算逻辑: 第二根到第N+1根bar的量
    total_volume = vol.sum()
    opening_volume = vol.slice(1, n_bars).sum()
    
    return pl.when(has_enough_data).then(
        opening_volume / (total_volume + 1e-12)
    ).otherwise(None)


def agg_cvpct(vol: pl.Expr) -> pl.Expr:
    """计算收盘时段成交量占比 (CVCPT)"""
    # 检查当天是否有足够的bar来计算
    n_bars = cfg.N_BARS
    has_enough_data = pl.count() >= n_bars
    # 计算逻辑: 倒数N根bar的量
    total_volume = vol.sum()
    closing_volume = vol.tail(n_bars).sum()
    
    return pl.when(has_enough_data).then(
        closing_volume / (total_volume + 1e-12)
    ).otherwise(None)


def agg_cret(close: pl.Expr) -> pl.Expr:
    """收盘半小时对数收益率"""
    # 检查当天是否有足够的bar来计算
    n_bars = cfg.N_BARS + 1
    has_enough_data = pl.count() >= n_bars
    
    # 计算逻辑: ln(最后一根bar的收盘价 / 倒数第N+1根bar的收盘价)
    end_price = close.last()
    start_price = close.tail(n_bars).first()
    
    return pl.when(has_enough_data).then(
        (end_price / (start_price + 1e-12)).log()
    ).otherwise(None)

def agg_oret(close: pl.Expr) -> pl.Expr:
    """开盘半小时对数收益率"""
    # 检查当天是否有足够的bar来计算
    n_bars = cfg.N_BARS + 1
    has_enough_data = pl.count() >= n_bars
    
    # 计算逻辑: ln(第N+1根bar的收盘价 / 第1根bar的收盘价)
    end_price = close.head(n_bars).last()
    start_price = close.first()
    
    return pl.when(has_enough_data).then(
        (end_price / (start_price + 1e-12)).log()
    ).otherwise(None)

def agg_bret(close: pl.Expr) -> pl.Expr:
    """中间时间收益率"""
    # 检查当天是否有足够的bar来计算
    n_bars = cfg.N_BARS + 1
    has_enough_data = pl.count() >= 2 * n_bars

    # 计算逻辑: ln(第N+1根bar的收盘价 / 倒数第N+1根bar的收盘价)
    end_price = close.tail(n_bars).first()
    start_price = close.head(n_bars).last()

    return pl.when(has_enough_data).then(
        (end_price / (start_price + 1e-12)).log()
    ).otherwise(None)

def agg_amret(close: pl.Expr) -> pl.Expr:
    """上午盘收益率"""
    # 检查当天是否有足够的bar来计算
    n_bars = 4 * cfg.N_BARS + 1
    has_enough_data = pl.count() >= n_bars

    # 计算逻辑: ln(第N+1根bar的收盘价 / 第1根bar的收盘价)
    end_price = close.head(n_bars).last()
    start_price = close.first()

    return pl.when(has_enough_data).then(
        (end_price / (start_price + 1e-12)).log()
    ).otherwise(None)

def agg_pmret(close: pl.Expr) -> pl.Expr:
    """下午盘收益率"""
    # 检查当天是否有足够的bar来计算
    n_bars = 4 * cfg.N_BARS + 1
    has_enough_data = pl.count() >= n_bars

    # 计算逻辑: ln(倒数第N+1根bar的收盘价 / 最后一根bar的收盘价)
    end_price = close.last()
    start_price = close.tail(n_bars).first()

    return pl.when(has_enough_data).then(
        (end_price / (start_price + 1e-12)).log()
    ).otherwise(None)

def agg_vhhi(vol: pl.Expr) -> pl.Expr:
    """计算成交量 HHI 指数"""
    total_volume = vol.sum()
    volume_ratios = vol / total_volume
    return (volume_ratios ** 2).sum()

def agg_rjump(close: pl.Expr) -> pl.Expr:
    """日内极端收益"""
    returns = pct_chg(close)
    return returns.max()

def agg_rvol(close: pl.Expr) -> pl.Expr:
    """收益率波动率 rvol"""
    returns = pct_chg(close) 
    return (returns ** 2).sum().sqrt()

def agg_rskew(close: pl.Expr) -> pl.Expr:
    """收益率偏度 rskew"""
    returns = pct_chg(close)
    return returns.skew()

def agg_rkurt(close: pl.Expr) -> pl.Expr:
    """收益率峰度 rkurt"""
    returns = pct_chg(close) 
    return returns.kurtosis()

def agg_vvol(vol: pl.Expr) -> pl.Expr:
    """成交量波动率（注：除以总成交量标准化）"""
    return vol.std() / vol.sum()

def agg_amihud(close: pl.Expr, amount: pl.Expr) -> pl.Expr:
    """
    计算 Amihud 非流动性指标 (Illiquidity)
    逻辑: Mean( |Rt| / Amount_t )
    含义: 单位成交金额带来的价格变动幅度。数值越大，流动性越差。
    """
    # 1. 计算分钟收益率的绝对值
    ret_abs = close.pct_change().abs()
    # 2. 计算每一分钟的冲击成本
    impact = ret_abs / (amount + 1e-12)
    # 3. 聚合求均值，忽略成交量为0k线
    return pl.when(amount > 0).then(impact).otherwise(None).mean() * 1e6

### 中金日内qrs因子
#
def agg_beta(y: pl.Expr, x: pl.Expr) -> pl.Expr:
    """
    计算线性回归斜率 Beta (QRS中的核心指标)
    逻辑: Y = alpha + Beta * X + epsilon
    Beta = Cov(X, Y) / Var(X) 
         = Corr(X, Y) * (Std(Y) / Std(X))
    中金研报: 
      Y 为 High (最高价), X 为 Low (最低价)
      Beta 越大，表明支撑强度(Low)对阻力(High)的推动越强
    """
    # 计算相关系数
    corr = pl.corr(y, x)
    # 计算标准差比值
    std_ratio = y.std() / (x.std() + 1e-12)
    
    return corr * std_ratio

def agg_r2(y: pl.Expr, x: pl.Expr) -> pl.Expr:
    """
    计算线性回归的判定系数 R^2
    逻辑: R^2 = Correlation(X, Y) ^ 2
    对应研报: 用于衡量 Beta 的有效性（噪音过滤）
    """
    return pl.corr(y, x).pow(2)

def agg_corr(y: pl.Expr, x: pl.Expr) -> pl.Expr:
    """
    计算相关系数 (辅助算子)
    """
    return pl.corr(y, x)

# --- 算子映射 ---
# 将 config 中的字符串映射到这里的函数
AGG_OPERATOR_MAP = {
    # 基础
    'sum': agg_sum,
    'max': agg_max,
    'min': agg_min,
    'first': agg_first,
    'last': agg_last,
    'std': agg_std,
    'skew': agg_skew,
    'kurt': agg_kurt,
    
    # 辅助
    'add': add,
    'sub': sub,
    'mul': mul,
    'div': div,
    'log_return': log_return, # 注意：这个返回的是元素级表达式
    'pct_chg': pct_chg,
    'ln': ln,
    'sign': sign,
    'sqrt': sqrt,
    'power': power,
    'delay': delay,
    'minute_pct_chg': minute_pct_chg,
    'beta': agg_beta,
    'corr': agg_corr,
    'r2': agg_r2,
    
    # 复杂
    'vwap': agg_vwap,
    'twap': agg_twap,
    'rvol': agg_rvol,
    'rskew': agg_rskew,
    'rkurt': agg_rkurt,
    'vhhi': agg_vhhi,
    'ovpct': agg_ovpct,
    'cvpct': agg_cvpct,
    'oret': agg_oret,
    'cret': agg_cret,
    'bret': agg_bret,
    'amret': agg_amret,
    'pmret': agg_pmret,
    'rjump': agg_rjump,
    'vvol': agg_vvol,
    'amihud': agg_amihud,

}