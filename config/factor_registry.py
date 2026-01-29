import inspect
import polars as pl
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Union, Callable, Dict, Optional
from engines.parser import extract_variables
from operators.base import OPERATOR_REGISTRY
from operators.signal_operators import ts_mean, ts_std, delay, div, sub, pct_chg
from config.settings import N_BARS


class AssetType(Enum):
    STOCK = "stock"
    INDEX = "index"

class DataFrequency(Enum):
    DAILY = "1d"
    MINUTE = "1m"

@dataclass
class ExternalSource:
    """描述外部数据来源"""
    table_name: str  # 对应 DataCatalog 的 Key
    col_name: str    # 物理 Parquet 中的列名
    # 如果是 Mapping 关联，需指定主表中用于关联的列名（即 Mapping 产生的列）
    join_on_field: Optional[str] = None 

@dataclass
class FactorDef:
    name: str               # 因子唯一标识
    category: str           # 物理存储文件夹名, 如果是引用外部特征，这里设为 'alias'
    expr: Union[str, Callable] = None # 支持两种计算逻辑：表达式字符串 或 Python函数
    
    # 属性配置
    source_freq: DataFrequency = DataFrequency.DAILY
    asset_type: AssetType = AssetType.STOCK
    
    # 依赖管理
    deps: List[str] = None 
    
    # 外部依赖配置 
    # 如果不为 None，说明这是一个从外部表引用的因子
    external: Optional[ExternalSource] = None


# === 注册表实例 ===
FACTOR_REGISTRY: Dict[str, FactorDef] = {}

def register(f: FactorDef):
    """如果显式填了 deps，则以deps为准"""
    # 检查重名，为避免重名，约定指数特征前加上'idx_'
    if f.name in FACTOR_REGISTRY:
        print(f"[Warning] Overwriting factor definition: {f.name}")
    
    # 自动推断依赖 (仅针对非 External 因子)
    if f.external is None and f.deps is None:
        raw_deps = set()
        
        # 1. 针对字符串表达式 (DSL)
        if isinstance(f.expr, str):
            # 使用 AST 解析出所有变量名，过滤算子名、数字
            vars_found = extract_variables(f.expr)
            raw_deps = {v for v in vars_found if v not in OPERATOR_REGISTRY}
            
        # 2. 针对 Python 函数 (Callable)
        elif callable(f.expr):
            sig = inspect.signature(f.expr)
            params = list(sig.parameters.keys())
            raw_deps = set(params)  # 提取除 'lf' 外的参数名作为依赖

        # 3. 排序并赋值 (保证确定性)
        f.deps = sorted(list(raw_deps))
    
    # 存入分层注册表
    FACTOR_REGISTRY[f.name] = f
    print(f"[Registry] Registered {f.name} (Cat: {f.category})")


# --- 注册 ---
# !!! 带'.'的变量名可能解析失败
# !!! 函数定义式最后生成的列名（.alias("xxx")）与注册的 name 必须一致
# !!! 函数定义式严禁修改行数（Filter/GroupBy Agg），只能做列变换


# --- 注册示例 ---

# ------------------------------------------------------------------
# Group 1: 指数特征
# ------------------------------------------------------------------

register(FactorDef(name="idx_lnret", category="momentum", asset_type=AssetType.INDEX, 
                   expr="sub(ln(close), ln(delay(close, 1)))"))
register(FactorDef(name="idx_lnopenret", category="momentum", asset_type=AssetType.INDEX, 
                   expr="sub(ln(open), ln(delay(open, 1)))"))
register(FactorDef(name="idx_lnhighret", category="momentum", asset_type=AssetType.INDEX, 
                   expr="sub(ln(high), ln(delay(high, 1)))"))
register(FactorDef(name="idx_lnlowret", category="momentum", asset_type=AssetType.INDEX, 
                   expr="sub(ln(low), ln(delay(low, 1)))"))

# ==============================================================================
# Group 2: 外部依赖定义 (Mappings & Aliases)
# ==============================================================================
# 用于股票特征计算时的外部数据挂载
# ------------------------------------------------------------------------------

# [Mapping] 中信行业代码
register(FactorDef(
    name="citicl1_code",
    category="mapping", # 不一定要写，仅作标记用
    asset_type=AssetType.STOCK,
    external=ExternalSource(
        table_name="info_citic_map",  # 指向 Catalog 中的映射表配置
        col_name="l1_code"            # 取 L1 文件中的 l1_code 列
    )
))
register(FactorDef(
    name="citicl2_code", category="mapping", asset_type=AssetType.STOCK,
    external=ExternalSource(
        table_name="info_citic_map", 
        col_name="l2_code"           
    )
))
register(FactorDef(
    name="citicl3_code",category="mapping", asset_type=AssetType.STOCK,
    external=ExternalSource(
        table_name="info_citic_map",  
        col_name="l3_code"            
    )
))

# --- 宽基指数基准广播 (Broadcast Alias) ---
register(FactorDef(
    name="lnret_csi300", category="momentum", asset_type=AssetType.INDEX, 
    external=ExternalSource(
        table_name="benchmark_csi300", # 指向 Catalog 中的 CSI300 配置
        col_name="idx_lnret"        # 指向 L2_INDEX_POOL 中的物理列名
    )
))
register(FactorDef(
    name="lnret_market", category="momentum", asset_type=AssetType.INDEX, 
    external=ExternalSource(
        table_name="benchmark_market", 
        col_name="idx_lnret"        
    )
))
register(FactorDef(
    name="lnhighret_market", category="momentum", asset_type=AssetType.INDEX, 
    external=ExternalSource(
        table_name="benchmark_market", 
        col_name="idx_lnhighret"        
    )
))
register(FactorDef(
    name="lnopenret_market", category="momentum", asset_type=AssetType.INDEX, 
    external=ExternalSource(
        table_name="benchmark_market", 
        col_name="idx_lnopenret"        
    )
))
register(FactorDef(
    name="lnlowret_market", category="momentum", asset_type=AssetType.INDEX, 
    external=ExternalSource(
        table_name="benchmark_market", 
        col_name="idx_lnlowret"        
    )
))

# [Alias - Mapping] 行业指数收益率
register(FactorDef(
    name="citicl1_lnret", category="momentum", asset_type=AssetType.INDEX,
    external=ExternalSource(
        table_name="index_citic_daily", # 指向 Catalog 中的行业指数配置
        col_name="idx_lnret",        # 指向 L2_INDEX_POOL 中的物理列名
        join_on_field="citicl1_code"   # 使用主表中的这个列去 Join
    ),
    deps=["citicl1_code"]# 显式声明依赖：必须先有行业代码，才能 Join 行业指数
))
register(FactorDef(
    name="citicl2_lnret", category="momentum", asset_type=AssetType.INDEX,
    external=ExternalSource(
        table_name="index_citic_daily", # 指向 Catalog 中的行业指数配置
        col_name="idx_lnret",        # 指向 L2_INDEX_POOL 中的物理列名
        join_on_field="citicl2_code"   # 使用主表中的这个列去 Join
    ),
    deps=["citicl2_code"]# 显式声明依赖：必须先有行业代码，才能 Join 行业指数
))
register(FactorDef(
    name="citicl3_lnret", category="momentum", asset_type=AssetType.INDEX,
    external=ExternalSource(
        table_name="index_citic_daily", # 指向 Catalog 中的行业指数配置
        col_name="idx_lnret",        # 指向 L2_INDEX_POOL 中的物理列名
        join_on_field="citicl3_code"   # 使用主表中的这个列去 Join
    ),
    deps=["citicl3_code"]# 显式声明依赖：必须先有行业代码，才能 Join 行业指数
))

# ==============================================================================
# 3. 股票内部特征 (L2 Stock Feature Pool)
# ==============================================================================

# --- Category: Price Basic (基础复权价格) ---
register(FactorDef(name="adjvol", category="adjprice", expr="div(vol, adj_factor)"))
register(FactorDef(name="adjvwap", category="adjprice", expr="mul(vwap, adj_factor)"))
register(FactorDef(name="adjtwap", category="adjprice", expr="mul(twap, adj_factor)"))

# --- Category: Momentum Daily (日频动量) ---
register(FactorDef(name="pct_change", category="momentum_daily", expr="sub(div(close, delay(close, 1)), 1)"))
register(FactorDef(name="lnret", category="momentum_daily", expr="sub(ln(close), ln(delay(close, 1)))"))
register(FactorDef(name="lnopenret", category="momentum_daily", expr="sub(ln(open), ln(delay(open, 1)))"))
register(FactorDef(name="lnhighret", category="momentum_daily", expr="sub(ln(high), ln(delay(high, 1)))"))
register(FactorDef(name="lnlowret", category="momentum_daily", expr="sub(ln(low), ln(delay(low, 1)))"))
register(FactorDef(name="lnhlret", category="momentum_daily", expr="sub(ln(high), ln(low))"))
register(FactorDef(name="lncoret", category="momentum_daily", expr="sub(ln(close), ln(open))"))
register(FactorDef(name="lnret_20d", category="momentum_daily", expr="sub(ln(close), ln(delay(close, 20)))"))
register(FactorDef(name="sqret", category="momentum_daily", expr="power(pct_chg(close, 1), 2)")) # 假设 pct_chg 算子存在
register(FactorDef(name="lnvwapret", category="momentum_daily", expr="ln(div(adjvwap, delay(adjvwap, 1)))"))
register(FactorDef(name="lntwapret", category="momentum_daily", expr="ln(div(adjtwap, delay(adjtwap, 1)))"))

# --- Category: Volatility (波动率/振幅) ---
# 注意：tr 需要在 ops 中定义 tr(high, low, close)
def tr(high: pl.Expr, low: pl.Expr, close: pl.Expr):
    """计算真实波幅 TR"""
    pre_close = delay(close, 1)
    range1 = high - low
    range2 = high - pre_close
    range3 = low - pre_close
    return pl.max_horizontal(range1, range2, range3)
register(FactorDef(name="tr", category="volatility", expr=tr))

# --- Category: Volume (量能) ---
register(FactorDef(name="volume_ratio_5", category="volume", expr="div(vol, ts_mean(delay(vol, 1), 5))"))
register(FactorDef(name="lnto_f", category="volume", expr="ln(ts_mean(turnover_rate_f, 5))"))

# --- Category: Pressure (压力/强弱) ---
register(FactorDef(name="apb", category="pressure", expr="mul(ln(div(adjtwap, adjvwap)), 1000)"))
register(FactorDef(name="arpp", category="pressure", expr="div(sub(adjtwap, low), sub(high, low))"))

# --- Category: Style (风格) ---
register(FactorDef(name="ln_total_mv", category="mv", expr="ln(total_mv)"))

# --- Category: Flags (状态/标签) ---
def touchup(pre_close: pl.Expr, high: pl.Expr, stock_code: pl.Expr, st_status: pl.Expr, trade_date: pl.Expr) -> pl.Expr:
    """
    根据A股各板块涨停规则进行判断
    - 主板：10%，ST股5%
    - 创业板(300/301开头)/科创板(688开头)：20%；ST股在2020/8/24前为5%，之后为20%
    - 北交所(.BJ结尾)：30%
    - 不看pct_chg，而是基于pre_close精确计算涨停价并四舍五入
    - 使用high与涨停价比较
    """
    # 显式地将pl.Catgorical类型的股票代码列转换为str
    code_str = stock_code.cast(pl.String)
    # 计算不同板块的涨停价阈值
    limit_up_price = (
        pl.when(code_str.str.ends_with(".BJ")).then(pre_close * 1.3)
        .when(code_str.str.starts_with("688")).then(pre_close * 1.2)
        .when(code_str.str.starts_with("300") | code_str.str.starts_with("301")).then(
            pl.when(st_status == 1)
            .then(
                pl.when(trade_date < pl.date(2020, 8, 24))
                .then(pre_close * 1.05)
                .otherwise(pre_close * 1.2)
            )
            .otherwise(pre_close * 1.2)
        )
        .when(st_status == 1).then(pre_close * 1.05)
        .otherwise(pre_close * 1.1)
    ).round(2) # 四舍五入到两位小数

    # 判断最高价是否达到或超过涨停价
    return (high >= limit_up_price).cast(pl.Int8)

def touchdown(pre_close: pl.Expr, low: pl.Expr, stock_code: pl.Expr, st_status: pl.Expr, trade_date: pl.Expr) -> pl.Expr:
    """
    根据A股各板块跌停规则进行判断
    - 主板：-10%，ST股-5%
    - 创业板(300/301开头)/科创板(688开头)：-20%；ST股在2020/8/24前为-5%，之后为-20%
    - 北交所(.BJ结尾)：-30%
    - 不再使用pct_chg，而是基于pre_close精确计算跌停价并四舍五入
    - 使用low与跌停价比较
    """
    # 显式地将pl.Catgorical类型的股票代码列转换为str
    code_str = stock_code.cast(pl.String)
    # 计算不同板块的跌停价阈值
    limit_down_price = (
        pl.when(code_str.str.ends_with(".BJ")).then(pre_close * 0.7)
        .when(code_str.str.starts_with("688")).then(pre_close * 0.8)
        .when(code_str.str.starts_with("300") | code_str.str.starts_with("301")).then(
            pl.when(st_status == 1)
            .then(
                pl.when(trade_date < pl.date(2020, 8, 24))
                .then(pre_close * 0.95)
                .otherwise(pre_close * 0.8)
            )
            .otherwise(pre_close * 0.8)
        )
        .when(st_status == 1).then(pre_close * 0.95)
        .otherwise(pre_close * 0.9)
    ).round(2) # 四舍五入到两位小数
    # 判断最低价是否达到或低于跌停价
    return (low <= limit_down_price).cast(pl.Int8)

register(FactorDef(name="touchup", category="flags", expr=touchup))
register(FactorDef(name="touchdown", category="flags", expr=touchdown))
register(FactorDef(name="winner", category="flags", expr="winner(cs_rank(lnret_20d), 0.8)"))
register(FactorDef(name="loser", category="flags", expr="loser(cs_rank(lnret_20d), 0.2)"))

# ==============================================================================
# 4. 超额收益因子 (Alpha Excess)
# ==============================================================================

# 市场超额 (Stock - Market)
register(FactorDef(name="ex_lnret", category="exret", expr="sub(lnret, lnret_market)"))
register(FactorDef(name="ex_lnopenret", category="exret", expr="sub(lnopenret, lnopenret_market)"))
register(FactorDef(name="ex_lnhighret", category="exret", expr="sub(lnhighret, lnhighret_market)"))
register(FactorDef(name="ex_lnlowret", category="exret", expr="sub(lnlowret, lnlowret_market)"))

# 行业超额 (Stock - Industry)
register(FactorDef(name="exlnret_citicl1", category="exret", expr="sub(lnret, citicl1_lnret)"))
register(FactorDef(name="exlnret_citicl2", category="exret", expr="sub(lnret, citicl2_lnret)"))
register(FactorDef(name="exlnret_citicl3", category="exret", expr="sub(lnret, citicl3_lnret)"))

# ------------------------------------------------------------------
# Minute Aggregations & Labels
# ------------------------------------------------------------------
# All minute factors now use generic intraday operators

# Import necessary operators at module level
from operators.signal_operators import (
    intraday_delay, intraday_head, intraday_tail,
    intraday_sum, intraday_mean, intraday_std, intraday_first, intraday_last,
    intraday_max, intraday_min, intraday_skew, intraday_kurt, intraday_corr
)

# --- Price Aggregations ---
def vwap(high: pl.Expr, low: pl.Expr, close: pl.Expr, vol: pl.Expr):
    """VWAP: sum(typical_price * vol) / sum(vol)"""
    typical_price = (high + low + close) / 3
    return intraday_sum(typical_price * vol) / (intraday_sum(vol))

register(FactorDef(name="vwap", category="minute_price", expr=vwap, source_freq=DataFrequency.MINUTE))

def twap(high: pl.Expr, low: pl.Expr, close: pl.Expr):
    """TWAP: mean(typical_price)"""
    typical_price = (high + low + close) / 3
    return intraday_mean(typical_price)

register(FactorDef(name="twap", category="minute_price", expr=twap, source_freq=DataFrequency.MINUTE))

# --- Session Returns ---
def cret(close: pl.Expr):
    start_price = intraday_tail(close, N_BARS+1)
    end_price = intraday_tail(close, 1)
    return (end_price / start_price).log()

register(FactorDef(name="cret", category="minute_ret", expr=cret, source_freq=DataFrequency.MINUTE))

def oret(close: pl.Expr):
    start_price = intraday_head(close, 1)
    end_price = intraday_head(close, N_BARS+1)
    return (end_price / start_price).log()

register(FactorDef(name="oret", category="minute_ret", expr=oret, source_freq=DataFrequency.MINUTE))

def bret(close: pl.Expr):
    start_price = intraday_head(close, N_BARS+1)
    end_price = intraday_tail(close, N_BARS+1)
    return (end_price / start_price).log()

register(FactorDef(name="bret", category="minute_ret", expr=bret, source_freq=DataFrequency.MINUTE))

def amret(close: pl.Expr):
    start_price = intraday_head(close, 1)
    end_price = intraday_head(close, 4*N_BARS+1)
    return (end_price / start_price).log()

register(FactorDef(name="amret", category="minute_ret", expr=amret, source_freq=DataFrequency.MINUTE))

def pmret(close: pl.Expr):
    start_price = intraday_tail(close, 4*N_BARS+1)
    end_price = intraday_tail(close, 1)
    return (end_price / start_price).log()

register(FactorDef(name="pmret", category="minute_ret", expr=pmret, source_freq=DataFrequency.MINUTE))

# --- Return Statistics ---
def rjump(close: pl.Expr):
    """Maximum intraday return jump"""
    returns = pct_chg(close, 1)  # Use registered operator
    return intraday_max(returns)

register(FactorDef(name="rjump", category="minute_ret", expr=rjump, source_freq=DataFrequency.MINUTE))

def rvol(close: pl.Expr):
    """Realized volatility (sqrt of sum of squared returns)"""
    returns = pct_chg(close, 1)
    return intraday_sum(returns ** 2).sqrt()

register(FactorDef(name="rvol", category="minute_ret", expr=rvol, source_freq=DataFrequency.MINUTE))

def rskew(close: pl.Expr):
    """Return skewness"""
    returns = pct_chg(close, 1)
    return intraday_skew(returns)

register(FactorDef(name="rskew", category="minute_ret", expr=rskew, source_freq=DataFrequency.MINUTE))

def rkurt(close: pl.Expr):
    """Return kurtosis"""
    returns = pct_chg(close, 1)
    return intraday_kurt(returns)

register(FactorDef(name="rkurt", category="minute_ret", expr=rkurt, source_freq=DataFrequency.MINUTE))

def sqrvol(close: pl.Expr):
    returns = pct_chg(close, 1).pow(2)
    return intraday_sum(returns ** 2).sqrt()

register(FactorDef(name="sqrvol", category="minute_ret", expr=sqrvol, source_freq=DataFrequency.MINUTE))

def sqrskew(close: pl.Expr):
    returns = pct_chg(close, 1).pow(2)
    return intraday_skew(returns)

register(FactorDef(name="sqrskew", category="minute_ret", expr=sqrskew, source_freq=DataFrequency.MINUTE))

def sqrkurt(close: pl.Expr):
    returns = pct_chg(close, 1).pow(2)
    return intraday_kurt(returns)

register(FactorDef(name="sqrkurt", category="minute_ret", expr=sqrkurt, source_freq=DataFrequency.MINUTE))

# --- Volume Statistics ---
def vhhi(vol: pl.Expr):
    """Volume HHI (Herfindahl index)"""
    total_vol = intraday_sum(vol)
    return intraday_sum((vol / total_vol) ** 2)

register(FactorDef(name="vhhi", category="minute_vol", expr=vhhi, source_freq=DataFrequency.MINUTE))

def vvol(vol: pl.Expr):
    """Volume volatility (std / sum)"""
    return intraday_std(vol) / intraday_sum(vol)

register(FactorDef(name="vvol", category="minute_vol", expr=vvol, source_freq=DataFrequency.MINUTE))

register(FactorDef(name="vskew", category="minute_vol", expr="intraday_skew(vol)", source_freq=DataFrequency.MINUTE))

register(FactorDef(name="vkurt", category="minute_vol", expr="intraday_kurt(vol)", source_freq=DataFrequency.MINUTE))

def ovpct(vol: pl.Expr):
    shift_vol = intraday_delay(vol, N_BARS+1)
    ov = intraday_sum(vol) - intraday_sum(shift_vol)
    return ov / intraday_sum(vol)

register(FactorDef(name="ovpct", category="minute_vol", expr=ovpct, source_freq=DataFrequency.MINUTE))

def cvpct(vol: pl.Expr):
    shift_vol = intraday_delay(vol, -N_BARS)
    cv = intraday_sum(vol) - intraday_sum(shift_vol)
    return cv / intraday_sum(vol)

register(FactorDef(name="cvpct", category="minute_vol", expr=cvpct, source_freq=DataFrequency.MINUTE))

register(FactorDef(name="ovol", category="minute_vol", expr="intraday_first(vol)", source_freq=DataFrequency.MINUTE))

register(FactorDef(name="cvol", category="minute_vol", expr="intraday_last(vol)", source_freq=DataFrequency.MINUTE))

# --- Liquidity ---
def amihud(close: pl.Expr, amount: pl.Expr):
    returns = pct_chg(close, 1)
    impact = returns.abs() / amount
    # Mean of valid impacts
    valid_impact = pl.when(amount > 0).then(impact).otherwise(None)
    return intraday_mean(valid_impact) * 1e6

register(FactorDef(name="amihud", category="minute_liquidity", expr=amihud, source_freq=DataFrequency.MINUTE))

# --- 中金QRS ---
def qrs_beta(high: pl.Expr, low: pl.Expr):
    corr = intraday_corr(high, low)
    std_ratio = intraday_std(high) / (intraday_std(low) + 1e-12)
    return corr * std_ratio

register(FactorDef(name="qrs_beta", category="qrs", expr=qrs_beta, source_freq=DataFrequency.MINUTE))

def qrs_r2(high: pl.Expr, low: pl.Expr):
    return intraday_corr(high, low) ** 2

register(FactorDef(name="qrs_r2", category="qrs", expr=qrs_r2, source_freq=DataFrequency.MINUTE))

def qrs_corr(high: pl.Expr, low: pl.Expr):
    return intraday_corr(high, low)

register(FactorDef(name="qrs_corr", category="qrs", expr=qrs_corr, source_freq=DataFrequency.MINUTE))

register(FactorDef(name="corr_prv", category="qrs", expr="intraday_corr(close, vol)", source_freq=DataFrequency.MINUTE))

register(FactorDef(name="corr_pvl", category="qrs", expr="intraday_corr(close, delay(vol, 1))", source_freq=DataFrequency.MINUTE))

# --- Range Volatility ---
register(FactorDef(name="rangevol", category="qrs", expr="intraday_std(div(high, low))", source_freq=DataFrequency.MINUTE))

# --- Category: Labels (标签/收益) ---
# 定义一个临时的 ffill close 用于计算标签
register(FactorDef(name="return_1d", category="label", expr="mul(sub(div(delay(ffill(close), -1), ffill(close)), 1), 100)"))
register(FactorDef(name="return_5d", category="label", expr="mul(sub(div(delay(ffill(close), -5), ffill(close)), 1), 100)"))
register(FactorDef(name="return_10d", category="label", expr="mul(sub(div(delay(ffill(close), -10), ffill(close)), 1), 100)"))
register(FactorDef(name="return_15d", category="label", expr="mul(sub(div(delay(ffill(close), -15), ffill(close)), 1), 100)"))
register(FactorDef(name="return_20d", category="label", expr="mul(sub(div(delay(ffill(close), -20), ffill(close)), 1), 100)"))

# 中性化标签
register(FactorDef(name="mvneu_cs_zscore_return_1d", category="label_processed", expr="cs_zscore(neutralize(return_1d, ln_total_mv))"))
register(FactorDef(name="mvneu_cs_zscore_return_5d", category="label_processed", expr="cs_zscore(neutralize(return_5d, ln_total_mv))"))
register(FactorDef(name="mvneu_cs_zscore_return_10d", category="label_processed", expr="cs_zscore(neutralize(return_10d, ln_total_mv))"))
register(FactorDef(name="mvneu_cs_zscore_return_20d", category="label_processed", expr="cs_zscore(neutralize(return_20d, ln_total_mv))"))
register(FactorDef(name="cs_zscore_return_1d", category="label_processed", expr="cs_zscore(return_1d)"))
register(FactorDef(name="cs_zscore_return_5d", category="label_processed", expr="cs_zscore(return_5d)"))
register(FactorDef(name="cs_zscore_return_10d", category="label_processed", expr="cs_zscore(return_10d)"))
register(FactorDef(name="cs_zscore_return_20d", category="label_processed", expr="cs_zscore(return_20d)"))

