import os
import polars as pl

# 路径配置
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(BASE_DIR, "data")

# L1 信息表
L1_INFO = os.path.join(DATA_DIR, "L1_RAW_DATA", "info")
L1_STOCK_DAILY = os.path.join('my_quant_data', 'ashare_daily')
#L1_STOCK_DAILY = os.path.join(DATA_DIR, "L1_RAW_DATA", "stock_daily")
L1_STOCK_MINUTE = os.path.join('my_quant_data', 'ashare_minute5')
#L1_STOCK_MINUTE = os.path.join(DATA_DIR, "L1_RAW_DATA", "stock_minute")
L1_INDEX_DAILY = os.path.join(DATA_DIR, "L1_RAW_DATA", "index_daily")
L1_INDEX_MARKET = os.path.join(L1_INDEX_DAILY, "market_index_daily")
L1_INDEX_CITIC = os.path.join(L1_INDEX_DAILY, "citic_index_daily")
# 未来可加: L1_INDEX_SW = os.path.join(L1_INDEX_DAILY, "sw_index_daily")
#L1_INDEX_DAILY = os.path.join(DATA_DIR, "L1_RAW_DATA", "index_daily")
L2_FEATURE_POOL = os.path.join(DATA_DIR, "L2_FEATURE_POOL")
L2_INDEX_POOL = os.path.join(DATA_DIR, "L2_INDEX_POOL")

L3_PROCESSED_FEAT = os.path.join(DATA_DIR, "L3_PROCESSED_FEAT")

# 核心字段名
DATE_COL = "trade_date"
DATETIME_COL = "datetime"
STOCK_COL = "stock_code"
INDEX_COL = "index_code"

# 特征计算配置
N_BARS = 6  # 默认 5 分钟线，30 分钟窗口有 6 个 bar
MARKET_BENCHMARK_CODE = '000001.SH'

# 内存优化配置
FLOAT_TYPE = pl.Float32  # 默认计算和读取精度
CAT_TYPE = pl.Categorical
INT_TYPE = pl.Int64
DATE_TYPE = pl.Date
DATETIME_TYPE = pl.Datetime(time_unit='us')

N_BARS = 6