import os
from . import dataset_config
from config import settings

# ==============================================================================
# 1. 基础配置
# ==============================================================================
MODEL_NAME = "factor_vae_v1"
DATASET_VERSION = dataset_config.DATASET_VERSION
SEQ_LEN = dataset_config.SEQ_LEN  # 从数据集配置同步

# ==============================================================================
# 2. 引用数据集配置
# ==============================================================================
# 最终模型的特征列表 (输出列名)
MODEL_FEATURE_LIST = list(dataset_config.FEATURE_CONFIG.keys())
MODEL_LABEL_LIST = dataset_config.LABEL_LIST

# ==============================================================================
# 3. 模型训练参数
# ==============================================================================
TRAIN_PARAMS = {
    "num_epochs": 100,
    "lr": 0.0003,
    "batch_size": 512,
    "hidden_size": 64,
    "num_factors": 32,
    "dropout": 0.1,
    "seed": 42
}

# 路径引用 (供训练阶段寻找数据)
L3_DATA_DIR = os.path.join(settings.L3_PROCESSED_FEAT, MODEL_NAME)

# ==============================================================================
# 4. 实验任务列表 (Batch Experiments)
# ==============================================================================
TASK_LIST = [
    {
        'SEED': 0,
        'LABEL': 'cs_zscore_return_10d', 
        'HIDDEN_SIZE': 64,
        'NUM_FACTOR': 48,
        'RECONSTRUCTION_LOSS': 1,
        'KL_DIVERGENCE': 2,
        'ORTHO_LOSS': 1,
        'PREDICTION_LOSS': 0.5
    },
]
