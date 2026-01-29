# config.py
import os

# --- 1. 核心常量 ---
IS_FULL_RUN = False

DATE_COL = 'trade_date'
DATETIME_COL = 'datetime'
STOCK_COL = 'stock_code'

MARKET_BENCHMARK_CODE = '000001.SH' # 假设上证指数代码 (用于 winner/loser)
MARKET_INDEX_LIST = ['000001.SH']

# 窗口长度
WINDOWS = [5, 10, 15, 20, 30]

# ovpct/cvpct所用参数
FEATURE_PARAMS = {
    'vol_concentration': {
        'interval_minutes': 30,  # 分析的窗口长度（例如开/收盘30分钟）
        'bar_freq_minutes': 5,   # 您当前使用的分钟线频率（5分钟）
                                 # 【未来只需将此值改为 1 即可适配1分钟数据】
    }
}
N_BARS = FEATURE_PARAMS['vol_concentration']['interval_minutes'] // FEATURE_PARAMS['vol_concentration']['bar_freq_minutes']


# --- 2. 路径配置 (Medallion 架构) ---
BASE_DIR = './data'

# L1 (Bronze) - 原始数据
L1_BRONZE_DIR = './my_quant_data'
L1_BRONZE_DAILY_DIR = os.path.join(L1_BRONZE_DIR, 'ashare_daily')
L1_BRONZE_MINUTE_DIR = os.path.join(L1_BRONZE_DIR, 'ashare_minute5')
L1_BRONZE_CITIC_DAILY_DIR = os.path.join(L1_BRONZE_DIR, 'citic_index', 'citic_index_daily')
L1_BRONZE_CITIC_MENBER_PATH = os.path.join(L1_BRONZE_DIR, 'citic_index', 'citic_member_all.parquet')
L1_BRONZE_INDUSTRY_MAP_PATH = os.path.join(L1_BRONZE_DIR, 'citic_index', 'citic_industry_map.parquet') 
L1_BRONZE_TRADE_CALENDAR_PATH = os.path.join(L1_BRONZE_DIR, 'utils', 'trade_calendar.parquet') 
L1_BRONZE_MARKET_INDEX_INFO_PATH = os.path.join(L1_BRONZE_DIR, 'market_index', 'market_index_info.parquet')
L1_BRONZE_MARKET_INDEX_DAILY_DIR = os.path.join(L1_BRONZE_DIR, 'market_index', 'market_index_daily')

# L2 (Silver) - 物化/聚合层
L2_SILVER_DIR = os.path.join(BASE_DIR, 'Level2_Silver')
L2_SILVER_AGG_DIR = os.path.join(L2_SILVER_DIR, 'minute_aggregated')
L2_SILVER_INDUSTRY_DAILY_MAP_DIR = os.path.join(L1_BRONZE_DIR, 'citic_index', 'citic_industry_map') 

# L3 (Gold) 
L3_GOLD_INDEX_FEATURES_DIR = os.path.join(BASE_DIR, 'Level3_Gold', 'index_features')
L3_GOLD_STOCK_FEATURES_DIR = os.path.join(BASE_DIR, 'Level3_Gold', 'stock_features')
L3_GOLD_STOCK_LABEL_DIR = os.path.join(BASE_DIR, 'Level3_Gold', 'labels')

# L4 (Platinum) - 时序/最终特征层
L4_PLATINUM_PROCESSED_FEAT_DIR = os.path.join(BASE_DIR, 'Level4_Plantinum', 'processed_features')
L4_PLATINUM_FACTORVAE_DIR =  os.path.join(BASE_DIR, 'Level4_Plantinum', 'FactorVAE_L4')

# L5 (Diamond) - 因子层
L5_DIAMOND_FACTOR_DIR = os.path.join(BASE_DIR, 'Level5_Diamond', 'Factors')

# --- 3. L2 (Silver) - 分钟聚合表达式 ---
#
MINUTE_AGG_FACTOR_EXPRESSIONS = [
    {
    # 价格
    'vwap': 'vwap(high, low, close, vol)',
    'twap': 'twap(high, low, close)', 
    # 动量
    'cret': 'cret(close)',
    'oret': 'oret(close)',
    'bret': 'bret(close)',
    'amret': 'amret(close)',
    'pmret': 'pmret(close)',
    'qrs_beta': 'beta(high, low)',
    'qrs_corr': 'corr(high, low)',
    'qrs_r2': 'r2(high, low)',
    'rjump': 'rjump(close)',
    # 量能
    'ovpct': 'ovpct(vol)',
    'cvpct': 'cvpct(vol)',
    'vhhi': 'vhhi(vol)',
    # 波动率
    'rvol': 'std(pct_chg(close))',
    'vvol': 'std(vol)',
    'rangevol': 'std(div(high, low))',
    'sqrvol': 'std(power(pct_chg(close), 2))',
    # 高阶特征
    'rskew': 'skew(pct_chg(close))',
    'vskew': 'skew(vol)',
    'sqrskew': 'skew(power(pct_chg(close), 2))',
    'rkurt': 'kurt(pct_chg(close))',
    'vkurt': 'kurt(vol)',
    'sqrkurt': 'kurt(power(pct_chg(close), 2))',
    # 流动性
    'amihud': 'amihud(close, amount)',
    'ovol': 'first(vol)',
    'cvol': 'last(vol)',
    # 量价相关性
    'corr_prv': 'corr(close, vol)',
    'corr_pvl': 'corr(close, delay(vol, 1))',
    },
]

# --- 4. L3 (Gold)  ---
# 指数特征
INDEX_FACTOR_STAGES = [
    # Stage 1: 基础 TS
    {
        'lnret': 'sub(ln(close), ln(delay(close, 1)))',
        'lnopenret': 'sub(ln(open), ln(delay(open, 1)))',
        'lnhighret': 'sub(ln(high), ln(delay(high, 1)))',
        'lnlowret': 'sub(ln(low), ln(delay(low, 1)))',
    },
]

# 股票特征
STOCK_FACTOR_STAGES = [
    # Stage 0: 基础日k
    {
        'adjvol': 'div(vol, adj_factor)'
    },
    # Stage 1: 动量反转
    {
        'adjvwap': 'mul(vwap, adj_factor)',
        'adjtwap': 'mul(twap, adj_factor)',
    },
    {
        'lnret': 'sub(ln(close), ln(delay(close, 1)))',
        'lnopenret': 'sub(ln(open), ln(delay(open, 1)))',
        'lnhighret': 'sub(ln(high), ln(delay(high, 1)))',
        'lnlowret': 'sub(ln(low), ln(delay(low, 1)))',
        'lnhlret': 'sub(ln(high), ln(low))',
        'lncoret': 'sub(ln(close), ln(open))',
        'sqret': 'power(pct_chg, 2)',
        'lnvwapret': 'ln(div(adjvwap, delay(adjvwap, 1)))',
        'lntwapret': 'ln(div(adjtwap, delay(adjtwap, 1)))',
        'lnret_20d': 'sub(ln(close), ln(delay(close, 20)))',
    },
    {
        'ex_lnret': 'sub(lnret, lnret_000001.SH)',
        'ex_lnopenret': 'sub(lnopenret, lnopenret_000001.SH)',
        'ex_lnhighret': 'sub(lnhighret, lnhighret_000001.SH)',
        'ex_lnlowret': 'sub(lnlowret, lnlowret_000001.SH)',
        'exlnret_citicl1index': 'sub(lnret, citicl1index_lnret)',
        'exlnret_citicl2index': 'sub(lnret, citicl2index_lnret)',
        'exlnret_citicl3index': 'sub(lnret, citicl3index_lnret)',
    },
    {
        'cs_rank_lnret_20d': 'cs_rank(lnret_20d)',
    },
    {
        'winner': 'winner(cs_rank_lnret_20d, 0.8)',
        'loser': 'loser(cs_rank_lnret_20d, 0.2)',
    },
    # Stage 2: 量能
    {
        'vol_delay1': 'delay(vol, 1)',
    },
    {   
        'volume_ratio_5': 'div(vol, ts_mean(vol_delay1, 5))',
        'lnto_f': 'ln(ts_mean(turnover_rate_f, 5))',
    },
    # Stage 3: 价格
    {
        'touchup': 'touchup(pre_close, high, stock_code, st_status, trade_date)',
        'touchdown': 'touchdown(pre_close, low, stock_code, st_status, trade_date)',
        'tr': 'max(max(sub(high, low), abs(sub(high, pre_close))), abs(sub(low, pre_close)))',
    },
    # Stage 4: 买卖压力
    {
        'apb': 'mul(ln(div(adjtwap, adjvwap)), 1000)',
        'arpp': 'div(sub(adjtwap, low), sub(high, low))',
    },
    # Stage 5: 市值
    {
        'ln_total_mv': 'ln(total_mv)',
    },
]
# 股票标签
LABEL_STAGES = [
    {
        'temp_close': 'ffill(close)',
    },
    {
        # 标签类
        'return_1d': 'mul(sub(div(delay(temp_close, -1), temp_close), 1), 100)',
        'return_5d': 'mul(sub(div(delay(temp_close, -5), temp_close), 1), 100)',
        'return_10d': 'mul(sub(div(delay(temp_close, -10), temp_close), 1), 100)',
        'return_15d': 'mul(sub(div(delay(temp_close, -15), temp_close), 1), 100)',
        'return_20d': 'mul(sub(div(delay(temp_close, -20), temp_close), 1), 100)',
    },
    {
        'mvneu_return_1d': 'neutralize(return_1d, ln_total_mv)',
        'mvneu_return_5d': 'neutralize(return_5d, ln_total_mv)',
        'mvneu_return_10d': 'neutralize(return_10d, ln_total_mv)',
        'mvneu_return_15d': 'neutralize(return_15d, ln_total_mv)',
        'mvneu_return_20d': 'neutralize(return_20d, ln_total_mv)',
    },
    {
        'cs_zscore_return_1d': 'cs_zscore(return_1d)',
        'cs_zscore_return_5d': 'cs_zscore(return_5d)',
        'cs_zscore_return_10d': 'cs_zscore(return_10d)',
        'cs_zscore_return_15d': 'cs_zscore(return_15d)',
        'cs_zscore_return_20d': 'cs_zscore(return_20d)',
    },
    {
        'mvneu_cs_zscore_return_1d': 'cs_zscore(mvneu_return_1d)',
        'mvneu_cs_zscore_return_5d': 'cs_zscore(mvneu_return_5d)',
        'mvneu_cs_zscore_return_10d': 'cs_zscore(mvneu_return_10d)',
        'mvneu_cs_zscore_return_15d': 'cs_zscore(mvneu_return_15d)',
        'mvneu_cs_zscore_return_20d': 'cs_zscore(mvneu_return_20d)',
    },
]

# --- 4. L4 (Plantinum)  ---
# 特征处理
# --- 1. 特征分组定义 ---

# A组：价格/水平类 (必须保持时间序列连续性，使用 ffill)
# 解释：停牌时价格应维持在前一交易日，填充0会被模型视为暴跌/破产。
FEAT_GROUP_FFILL = [
    'adjopen', 'adjhigh', 'adjlow', 'adjclose', 'adjpre_close', 
    'adjvwap', 'adjtwap', 
    'ln_total_mv',
    # 如果有原始价格未复权的也放在这
] # 7+1个

# B组：收益/量能/方向类 (物理意义上缺失即为0，使用 fill_constant 0)
# 解释：停牌期间收益率为0，成交量为0，这是物理事实。
FEAT_GROUP_ZERO = [
    # 基础量价变化
    'adjchange', 'pct_chg', 'adjvol', 'amount',
    # 动量反转 (Returns)
    'lnret', 'lnopenret', 'lnhighret', 'lnlowret', 'lnhlret', 'lncoret', 
    'sqret', 'lnvwapret', 'lntwapret',
    # 超额收益
    'ex_lnret', 'ex_lnopenret', 'ex_lnhighret', 'ex_lnlowret', 
    'exlnret_citicl1index', 'exlnret_citicl2index', 'exlnret_citicl3index',
    # 分时收益
    'cret', 'oret', 'bret', 'amret', 'pmret', 'rjump',
    # 量能特征 (Vol)
    'ovpct', 'cvpct', 'vhhi', 'volume_ratio_5', 
    # 波动率 (Volatilities) - 停牌期间波动率为0
    'rvol', 'vvol', 'rangevol', 'sqrvol',
    # 标签/状态 (Flags)
    'winner', 'loser', 'touchup', 'touchdown', 'tr'
] # 39个

# C组：高阶统计/比率/分布类 (使用截面均值填充 fill_cs_mean)
# 解释：例如偏度、相关性、换手率。若缺失，填充0可能代表"无相关"或"正态"，
# 这是一种强假设。对于深度学习，填充"市场平均值"（标准化后为0）是更安全的中性信号。
FEAT_GROUP_MEAN = [
    # 统计特征
    'qrs_r2', 'qrs_beta', 'qrs_corr',
    'rskew', 'vskew', 'sqrskew',
    'rkurt', 'vkurt', 'sqrkurt',
    # 复杂量价
    'lnto_f',   # 对数换手率，缺失时用市场平均换手更合理
    'apb',      # 买卖压力
    'arpp',     # 强弱指标
    'amihud',   # 非流动性，0代表极度流动，缺失应用平均值代替
    'cvol', 'ovol',
    'corr_pvl', 'corr_prv'
] # 17个

# --- 2. 自动生成处理流程配置 ---
# 命名规范：{填充方式}_neu_{原特征名}
# 流程：MAD去极值 -> 填充 -> 中性化 -> 截面Z-Score

FEAT_PROCESS_STAGES = [

]

### 生成winsorize配置
for col in FEAT_GROUP_FFILL + FEAT_GROUP_ZERO + FEAT_GROUP_MEAN:
    feat_name = f"temp_{col}"
    # 表达式逻辑: mad
    expr = f"mad({col})"
    FEAT_PROCESS_STAGES.append({feat_name: expr})

### 生成impute配置
# FFILL 组配置
for col in FEAT_GROUP_FFILL:
    feat_name = f"temp_{col}"
    # 表达式逻辑: ffill 
    expr = f"ffill(temp_{col})"
    FEAT_PROCESS_STAGES.append({feat_name: expr})
# ZERO 组配置
for col in FEAT_GROUP_ZERO:
    feat_name = f"temp_{col}"
    # 表达式逻辑: fill_constant(0)
    expr = f"fill_constant(temp_{col}, 0)"
    FEAT_PROCESS_STAGES.append({feat_name: expr})
# CS_MEAN 组配置
for col in FEAT_GROUP_MEAN:
    feat_name = f"temp_{col}"
    # 表达式逻辑: fill_cs_mean 
    expr = f"fill_cs_mean(temp_{col})"
    FEAT_PROCESS_STAGES.append({feat_name: expr})

### 生成zscore配置
for col in FEAT_GROUP_FFILL + FEAT_GROUP_ZERO + FEAT_GROUP_MEAN:
    feat_name = f"cs_zscore_{col}"
    # 表达式逻辑: mad
    expr = f"cs_zscore({col})"
    FEAT_PROCESS_STAGES.append({feat_name: expr})


### L5 因子层 ###
FACTOR_STAGES = [
    {
        'temp_cs_zscore_return_1d_Seed0_H32_F48_Rec1_KL1_Ort0_Pre0_epoch36': 'cs_zscore(cs_zscore_return_1d_Seed0_H32_F48_Rec1_KL1_Ort0_Pre0_epoch36)',
        'temp_cs_zscore_return_1d_Seed0_H64_F12_Rec1_KL2_Ort0_Pre1_epoch57': 'cs_zscore(cs_zscore_return_1d_Seed0_H64_F12_Rec1_KL2_Ort0_Pre1_epoch57)',
    },
    {
        'temp_cs_zscore_return_5d_Seed0_H16_F8_Rec1_KL1_Ort0.5_Pre0_epoch49': 'cs_zscore(cs_zscore_return_5d_Seed0_H16_F8_Rec1_KL1_Ort0.5_Pre0_epoch49)',
        'temp_cs_zscore_return_5d_Seed0_H24_F12_Rec1_KL1_Ort0.5_Pre1_epoch35': 'cs_zscore(cs_zscore_return_5d_Seed0_H24_F12_Rec1_KL1_Ort0.5_Pre1_epoch35)',
        'temp_cs_zscore_return_5d_Seed0_H32_F48_Rec1_KL1_Ort0_Pre0_epoch30': 'cs_zscore(cs_zscore_return_5d_Seed0_H32_F48_Rec1_KL1_Ort0_Pre0_epoch30)',
        'temp_cs_zscore_return_5d_Seed0_H32_F48_Rec1_KL1_Ort0_Pre0_epoch35': 'cs_zscore(cs_zscore_return_5d_Seed0_H32_F48_Rec1_KL1_Ort0_Pre0_epoch35)',    
    },
    {
        'temp_cs_zscore_return_10d_Seed0_H16_F8_Rec1_KL1_Ort0.5_Pre0_epoch39': 'cs_zscore(cs_zscore_return_10d_Seed0_H16_F8_Rec1_KL1_Ort0.5_Pre0_epoch39)',
        'temp_cs_zscore_return_10d_Seed0_H24_F12_Rec1_KL1_Ort1_Pre0_epoch26': 'cs_zscore(cs_zscore_return_10d_Seed0_H24_F12_Rec1_KL1_Ort1_Pre0_epoch26)',
        'temp_cs_zscore_return_10d_Seed0_H24_F12_Rec1_KL1_Ort1_Pre0_epoch39': 'cs_zscore(cs_zscore_return_10d_Seed0_H24_F12_Rec1_KL1_Ort1_Pre0_epoch39)',
        'temp_cs_zscore_return_10d_Seed0_H64_F16_Rec1_KL2_Ort1_Pre0_epoch13': 'cs_zscore(cs_zscore_return_10d_Seed0_H64_F16_Rec1_KL2_Ort1_Pre0_epoch13)',
        'temp_cs_zscore_return_10d_Seed0_H64_F16_Rec1_KL2_Ort1_Pre0_epoch35': 'cs_zscore(cs_zscore_return_10d_Seed0_H64_F16_Rec1_KL2_Ort1_Pre0_epoch35)',
        'temp_cs_zscore_return_10d_Seed0_H64_F48_Rec1_KL2_Ort1_Pre0.5_epoch13': 'cs_zscore(cs_zscore_return_10d_Seed0_H64_F48_Rec1_KL2_Ort1_Pre0.5_epoch13)',
    },
    {
        'temp_cs_zscore_return_20d_Seed0_H32_F16_Rec1_KL1_Ort1_Pre1_epoch11': 'cs_zscore(cs_zscore_return_20d_Seed0_H32_F16_Rec1_KL1_Ort1_Pre1_epoch11)',
        'temp_cs_zscore_return_20d_Seed0_H32_F16_Rec1_KL1_Ort1_Pre1_epoch16': 'cs_zscore(cs_zscore_return_20d_Seed0_H32_F16_Rec1_KL1_Ort1_Pre1_epoch16)',
        'temp_cs_zscore_return_20d_Seed0_H64_F16_Rec1_KL1_Ort1_Pre2_epoch16': 'cs_zscore(cs_zscore_return_20d_Seed0_H64_F16_Rec1_KL1_Ort1_Pre2_epoch16)',
        'temp_cs_zscore_return_20d_Seed42_H32_F48_Rec1_KL1_Ort0_Pre0_epoch17': 'cs_zscore(cs_zscore_return_20d_Seed42_H32_F48_Rec1_KL1_Ort0_Pre0_epoch17)',
        'temp_cs_zscore_return_20d_Seed42_H48_F16_Rec1_KL1_Ort1_Pre2_epoch17': 'cs_zscore(cs_zscore_return_20d_Seed42_H48_F16_Rec1_KL1_Ort1_Pre2_epoch17)',
    },
    {
        'factorvae_20d': 'cs_rank(add(add(add(add(temp_cs_zscore_return_20d_Seed0_H32_F16_Rec1_KL1_Ort1_Pre1_epoch11, temp_cs_zscore_return_20d_Seed0_H32_F16_Rec1_KL1_Ort1_Pre1_epoch16), temp_cs_zscore_return_20d_Seed0_H64_F16_Rec1_KL1_Ort1_Pre2_epoch16), temp_cs_zscore_return_20d_Seed42_H32_F48_Rec1_KL1_Ort0_Pre0_epoch17), temp_cs_zscore_return_20d_Seed42_H48_F16_Rec1_KL1_Ort1_Pre2_epoch17))',
        'factorvae_10d': 'cs_rank(add(add(add(add(temp_cs_zscore_return_10d_Seed0_H16_F8_Rec1_KL1_Ort0.5_Pre0_epoch39, temp_cs_zscore_return_10d_Seed0_H24_F12_Rec1_KL1_Ort1_Pre0_epoch26), temp_cs_zscore_return_10d_Seed0_H64_F16_Rec1_KL2_Ort1_Pre0_epoch13), temp_cs_zscore_return_10d_Seed0_H64_F16_Rec1_KL2_Ort1_Pre0_epoch35), temp_cs_zscore_return_10d_Seed0_H64_F48_Rec1_KL2_Ort1_Pre0.5_epoch13))',
        'factorvae_5d': 'cs_rank(add(add(add(temp_cs_zscore_return_5d_Seed0_H16_F8_Rec1_KL1_Ort0.5_Pre0_epoch49, temp_cs_zscore_return_5d_Seed0_H24_F12_Rec1_KL1_Ort0.5_Pre1_epoch35), temp_cs_zscore_return_5d_Seed0_H32_F48_Rec1_KL1_Ort0_Pre0_epoch30), temp_cs_zscore_return_5d_Seed0_H32_F48_Rec1_KL1_Ort0_Pre0_epoch35))',
        'factorvae_1d': 'cs_rank(add(temp_cs_zscore_return_1d_Seed0_H64_F12_Rec1_KL2_Ort0_Pre1_epoch57, temp_cs_zscore_return_1d_Seed0_H32_F48_Rec1_KL1_Ort0_Pre0_epoch36))',
    },

]