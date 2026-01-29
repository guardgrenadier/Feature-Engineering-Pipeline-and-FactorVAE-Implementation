import os
from config import settings

# ==============================================================================
# 1. 基础配置
# ==============================================================================
DATASET_NAME = "FactorVAE_Standard"
SEQ_LEN = 30  # 序列长度，决定了 L4 HDF5 的时间维度
DATASET_VERSION = f"v1_seq{SEQ_LEN}"


# ==============================================================================
# 2. 特征工程定义 (Feature Pipeline)
# ==============================================================================
# 格式: { 输出列名: [原始特征名, 算子1, 算子2, ...] }
# 系统会按照顺序嵌套算子，例如: ["adjopen", "mad", "cs_zscore"] -> cs_zscore(mad(adjopen))

# 定义标准处理流 (常用的组合)
BASE_FLOW = ["mad(k=5.0)", "ffill()", "neutralize(ln_total_mv, citicl1_code)", "cs_zscore"]
FILL_0_FLOW = ["mad(k=5.0)", "fill_constant(0)", "neutralize(ln_total_mv, citicl1_code)", "cs_zscore"]
FILL_CSMEAN_FLOW = ["mad(k=5.0)", "fill_cs_mean(industry=citicl1_code)", "neutralize(ln_total_mv, citicl1_code)", "cs_zscore"]
# COMPLEX_FLOW = ["mad(k=5.0)", "ffill(limit=20)", "fill_cs_mean(industry='citicl1_code')", "fill_constant(0.0)", "neutralize(market_value='ln_total_mv', industry='citicl1_code')", "cs_zscore"]
RAW_FLOW = [] # 不处理

FEATURE_CONFIG = {
    # 1. 基础日线价格 (11个) - 应用标准流水线
    **{f"{f}": [f] + BASE_FLOW for f in [
        'adjopen', 'adjhigh', 'adjlow', 'adjclose', 'adjpre_close', 
        'adjchange', 'pct_change', 'adjvol', 'amount', 'adjvwap', 'adjtwap'
    ]},
    
    # 2. 动量类 (9个)
    **{f"{f}": [f] + BASE_FLOW for f in [
        'lnret', 'lnopenret', 'lnhighret', 'lnlowret', 'lnhlret', 'lncoret', 
        'sqret', 'lnvwapret', 'lntwapret'
    ]},
    
    # 3. 超额收益 (7个)
    **{f"{f}": [f] + BASE_FLOW for f in [
        'ex_lnret', 'ex_lnopenret', 'ex_lnhighret', 'ex_lnlowret', 
        'exlnret_citicl1', 'exlnret_citicl2', 'exlnret_citicl3'
    ]},
    
    # 4. 分钟聚合特征 (31个)
    **{f"{f}": [f] + BASE_FLOW for f in [
        'cret', 'oret', 'bret', 'amret', 'pmret', 'rjump',
        'qrs_r2', 'qrs_beta', 'qrs_corr',
        'ovpct', 'cvpct', 'vhhi', 'volume_ratio_5', 'lnto_f',
        'tr', 'apb', 'arpp', 
        'rvol', 'vvol', 'rangevol', 'sqrvol',
        'rskew', 'vskew', 'sqrskew', 'rkurt', 'vkurt', 'sqrkurt',
        'amihud', 'cvol', 'ovol',
        'corr_pvl', 'corr_prv'
    ]},
    
    # 5. 市值特征 (1个)
    "ln_total_mv": ["ln_total_mv"] + BASE_FLOW,
    
    # 6. 原始值特征 (不处理，对应 Config 中的 dummy用原始值)
    "winner": ["winner"] + RAW_FLOW,
    "loser": ["loser"] + RAW_FLOW,
    "touchup": ["touchup"] + RAW_FLOW,
    "touchdown": ["touchdown"] + RAW_FLOW,
}

# ==============================================================================
# 3. 标签定义 (Labels - 严禁处理)
# ==============================================================================
# 标签直接从 L2 读取，不应用任何 pipeline
LABEL_LIST = [
    "return_1d", "return_5d", "return_10d", "return_20d",
    "mvneu_cs_zscore_return_1d", "mvneu_cs_zscore_return_5d", "mvneu_cs_zscore_return_10d", "mvneu_cs_zscore_return_20d"
]

# ==============================================================================
# 4. 辅助列 (用于 Pipeline 内部，如中性化的市值、行业)
# ==============================================================================
AUX_COLS = ["ln_total_mv", "citicl1_code"]
