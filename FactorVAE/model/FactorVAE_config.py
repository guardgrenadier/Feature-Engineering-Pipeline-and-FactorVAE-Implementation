import os
import sys

# 将项目根目录加入 Path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from FactorVAE import model_config as m_cfg
from FactorVAE import dataset_config as d_cfg
from config import settings

# =========================================================
# 0. 核心常量
# =========================================================
DATE_COL = settings.DATE_COL
DATETIME_COL = settings.DATETIME_COL
STOCK_COL = settings.STOCK_COL

# =========================================================
# 1. 路径配置 (对接新管道)
# =========================================================
BASE_DIR = settings.DATA_DIR
L3_PROCESSED_ROOT = os.path.join(BASE_DIR, 'L3_PROCESSED_FEAT')

MODEL_VERSION = d_cfg.DATASET_VERSION
MODEL_NAME = m_cfg.MODEL_NAME
L3_GOLD_CONSOLIDATED_DIR = os.path.join(L3_PROCESSED_ROOT, MODEL_NAME)

# 兼容旧代码的路径别名
L3_GOLD_STOCK_FEATURES_DIR = L3_GOLD_CONSOLIDATED_DIR
L3_GOLD_STOCK_LABEL_DIR = L3_GOLD_CONSOLIDATED_DIR
L4_PLATINUM_PROCESSED_FEAT_DIR = L3_GOLD_CONSOLIDATED_DIR

FACTORVAE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MATERIALIZED_DATASET_DIR = os.path.join(FACTORVAE_ROOT, 'materialized_dataset/')
MODEL_SAVE_DIR = os.path.join(FACTORVAE_ROOT, 'best_models/')
RESULTS_DIR = os.path.join(FACTORVAE_ROOT, 'results/')
TEST_RESULT_DIR = os.path.join(FACTORVAE_ROOT, 'test/')

# =========================================================
# 2. 特征与标签管理
# =========================================================
FEATURE_COLUMNS = m_cfg.MODEL_FEATURE_LIST
LABEL_COLUMNS = m_cfg.MODEL_LABEL_LIST

# =========================================================
# 3. 训练参数 (引用 m_cfg)
# =========================================================
SEQ_LEN = m_cfg.SEQ_LEN
NUM_FEATURES = len(FEATURE_COLUMNS)
NUM_LATENT = NUM_FEATURES
NUM_FACTOR = m_cfg.TRAIN_PARAMS.get("num_factors", 32)
HIDDEN_SIZE = m_cfg.TRAIN_PARAMS.get("hidden_size", 64)
LR = m_cfg.TRAIN_PARAMS.get("lr", 0.0003)
SEED = m_cfg.TRAIN_PARAMS.get("seed", 42)
NUM_EPOCHS = m_cfg.TRAIN_PARAMS.get("num_epochs", 100)

# 其他常量保留默认或从配置取
NUM_PORTFOLIO = 128
RECONSTRUCTION_LOSS = 1
KL_DIVERGENCE = 1
ORTHO_LOSS = 1
PREDICTION_LOSS = 1
NUM_DAYS_PER_EPOCH = 200
NUM_WORKERS = 8
LABEL = LABEL_COLUMNS[0] if LABEL_COLUMNS else 'return_1d'
PATIENCE = 100
TEST_IC_INTERVAL = 5
AUTOSAVE_EPOCH = 1

# =========================================================
# 4. 时间切分 (保持默认)
# =========================================================
TRAIN_START = '2015-01-01'
TRAIN_END   = '2021-12-31'
VALID_START = '2022-02-01'
VALID_END   = '2025-08-31'
TEST_START  = '2022-02-01'
TEST_END    = '2025-08-31'

# =========================================================
# 5. 实验任务列表 (从 m_cfg 引用)
# =========================================================
TASK_LIST = getattr(m_cfg, 'TASK_LIST', [])