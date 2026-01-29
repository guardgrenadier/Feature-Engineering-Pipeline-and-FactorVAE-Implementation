import sys
import os
import glob
current_dir = os.path.dirname(os.path.abspath(__file__))
root_path = os.path.abspath(os.path.join(current_dir, "../../"))
if root_path not in sys.path:
    sys.path.append(root_path)
import torch
import polars as pl
import polars.selectors as cs
import pandas as pd
import numpy as np
import re
import gc
import argparse
from datetime import datetime, timedelta, date
from collections import defaultdict
from tqdm.auto import tqdm

# === 项目模块引用 ===
import FactorVAE_config as cfg_fvae       # 模型相关配置
from feature_generator import config as cfg_data                 # 数据路径配置 (引用 L1_BRONZE_DAILY_DIR)

from module import FactorVAE, FeatureExtractor, FactorDecoder, FactorEncoder, FactorPredictor, AlphaLayer, BetaLayer
from dataset import TSDatasetH, DateGroupedBatchSampler
from utils import set_seed

# ================= 配置部分 =================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# 在一次 Batch 中并行推理的最大模型数量 (显存优化)
MAX_MODELS_IN_BATCH = 40 
# 回溯天数 (保证 TSDatasetH 能取到 SEQ_LEN=30 的数据，60天通常足够涵盖停牌)
LOOKBACK_BUFFER_DAYS = 60 

# ================= 辅助函数 =================
def get_dates_to_process(force_full_run: bool, source_dir: str, target_dir: str = None) -> list:
    """
    核心逻辑：比较源目录(L1)和目标目录(L3)，找出需要处理的日期列表。
    """
    # 1. 发现源目录 (L1) 的所有日期
    # 我们以 L1 Daily 为基准，因为它定义了有哪些交易日
    l1_partitions = glob.glob(os.path.join(source_dir, 'dt=*'))
    if not l1_partitions:
        print(f"错误：在源目录 {source_dir} 中没有找到 'dt=' 分区。")
        return [], []
    
    # 提取日期字符串 (例如 "2023-01-01")
    l1_dates = {os.path.basename(p).split('=')[-1] for p in l1_partitions}
    
    if force_full_run:
        print("模式: 全量重建 (Force Full Run)")
        dates_to_process = sorted(list(l1_dates))
        dates_to_process_date = [datetime.strptime(d, '%Y-%m-%d').date() for d in dates_to_process]
        return dates_to_process, dates_to_process_date
    
    # 2. 发现目标目录 (L3) 已有的日期
    if not os.path.exists(target_dir):
        l3_dates = set()
    else:
        l3_partitions = glob.glob(os.path.join(target_dir, 'dt=*'))
        l3_dates = {os.path.basename(p).split('=')[-1] for p in l3_partitions}
    
    # 3. 计算差集 (L1有 但 L3没有 的日期)
    dates_to_process = sorted(list(l1_dates - l3_dates))
    
    if not dates_to_process:
        print("无需更新：L3 股票特征库已是最新。")
        return [], []
        
    print(f"发现 {len(dates_to_process)} 个新日期需要处理。")
    
    dates_to_process_date = [datetime.strptime(d, '%Y-%m-%d').date() for d in dates_to_process]
    
    return dates_to_process, dates_to_process_date

def parse_config_from_folder(folder_name):
    """从模型文件夹名解析 Hidden Size 和 Num Factors"""
    params = {}
    h_match = re.search(r'_H(\d+)_', folder_name)
    params['hidden_size'] = int(h_match.group(1)) if h_match else cfg_fvae.HIDDEN_SIZE
    f_match = re.search(r'_F(\d+)_', folder_name)
    params['num_factor'] = int(f_match.group(1)) if f_match else cfg_fvae.NUM_FACTOR
    return params

def build_model_structure(hidden_size, num_factor):
    """构建模型骨架"""
    feature_extractor = FeatureExtractor(num_latent=cfg_fvae.NUM_LATENT, hidden_size=hidden_size)
    factor_encoder = FactorEncoder(num_factors=num_factor, num_portfolio=cfg_fvae.NUM_PORTFOLIO, hidden_size=hidden_size)
    alpha_layer = AlphaLayer(hidden_size)
    beta_layer = BetaLayer(hidden_size, num_factor)
    factor_decoder = FactorDecoder(alpha_layer, beta_layer)
    factor_predictor = FactorPredictor(hidden_size, num_factor)
    
    model = FactorVAE(feature_extractor, factor_encoder, factor_decoder, factor_predictor)
    return model

def scan_model_groups():
    """扫描所有最佳模型，按架构分组"""
    groups = defaultdict(list)
    model_dir = cfg_fvae.SELECT_MODEL_DIR # 或者是 cfg.MODEL_SAVE_DIR，视你的文件存放位置而定
    
    if not os.path.exists(model_dir):
        print(f"[Error] 模型目录不存在: {model_dir}")
        return groups

    task_folders = [f for f in os.listdir(model_dir) if os.path.isdir(os.path.join(model_dir, f))]
    
    count = 0
    for task_folder in task_folders:
        task_path = os.path.join(model_dir, task_folder)
        conf = parse_config_from_folder(task_folder)
        key = (conf['hidden_size'], conf['num_factor'])
        
        # 查找 .pt 文件
        pt_files = glob.glob(os.path.join(task_path, "*.pt"))
        
        for pt_file in pt_files:
            filename = os.path.basename(pt_file)
            epoch_match = re.search(r'epoch_(\d+)', filename)
            epoch_str = epoch_match.group(1) if epoch_match else "unknown"
            
            # 因子列名：文件夹名_epochX
            factor_name = f"{task_folder}_epoch{epoch_str}"
            
            groups[key].append({
                'ckpt_path': pt_file,
                'factor_name': factor_name,
                'hidden_size': conf['hidden_size'],
                'num_factor': conf['num_factor']
            })
            count += 1
            
    print(f">>> 已加载 {count} 个模型权重，分为 {len(groups)} 组架构。")
    return groups

# ================= 核心流程 =================

def load_l4_data(target_date_str):
    """
    1. 读取 L4 特征数据 (Target Date - Buffer ~ Target Date)
    2. 返回 Pandas DataFrame (MultiIndex)
    """
    target_date = pd.Timestamp(target_date_str).date()
    start_date = target_date - timedelta(days=LOOKBACK_BUFFER_DAYS)
    
    print(f">>>正在加载 L4 特征数据: {start_date} ~ {target_date}")
    
    # 使用 Polars 扫描并过滤
    # 注意：确保 L4 目录下有 parquet 文件
    try:
        q4 = pl.scan_parquet(os.path.join(cfg_data.L4_PLATINUM_PROCESSED_FEAT_DIR, "**/*.parquet"))
        q3 = pl.scan_parquet(os.path.join(cfg_data.L3_GOLD_STOCK_FEATURES_DIR, "**/*.parquet"))
        # 谓词下推
        date_filter = (pl.col('dt') >= start_date) & (pl.col('dt') <= target_date)

        q4 = q4.filter(date_filter)
        q3 = q3.filter(date_filter)

        q_merged = q4.join(q3, on=[cfg_fvae.DATE_COL, cfg_fvae.STOCK_COL], how="left", suffix="_l3")
        
        # 筛选需要的列 (Time, Code + Features)
        cols_to_select = [cfg_fvae.DATE_COL, cfg_fvae.STOCK_COL] + cfg_fvae.FEATURE_COLUMNS

        # 检查列是否存在略过，假设 L4 已经是对齐的
        df_pl = q_merged.select(cols_to_select).collect()
        
    except Exception as e:
        print(f"[Error] 读取 L4 数据失败: {e}")
        return None

    if df_pl.height == 0:
        print(f"[Warning] 时间段内无数据。")
        return None

    # 转 Pandas 并设置索引适配 TSDatasetH
    df_pd = df_pl.to_pandas()
    df_pd[cfg_fvae.DATE_COL] = pd.to_datetime(df_pd[cfg_fvae.DATE_COL])
    
    # 改名适配 dataset.py 的硬编码 'datetime', 'instrument'
    df_pd = df_pd.rename(columns={cfg_fvae.DATE_COL: 'datetime', cfg_fvae.STOCK_COL: 'instrument'})
    df_pd = df_pd.set_index(['datetime', 'instrument']).sort_index()
    
    return df_pd

def prepare_tensor_for_inference(df_pd, target_date_str):
    """
    将 Pandas 数据转换为模型输入的 Tensor
    使用 TSDatasetH + DateGroupedBatchSampler
    """
    print(f">>> 构建时序 Tensor...")
    
    # 1. 初始化 Dataset (处理 Lookback 和 Padding)
    # start/end 覆盖整个 df_pd 即可，具体日期由 sampler 挑选
    ds = TSDatasetH(df_pd, step_len=cfg_fvae.SEQ_LEN, 
                    start=df_pd.index.levels[0].min(), 
                    end=df_pd.index.levels[0].max(),
                    fillna_type='ffill')
    
    # 2. 初始化 Sampler (利用新修改的 subset_index)
    sampler = DateGroupedBatchSampler(ds, shuffle=False)
    
    # 3. 获取目标日期的索引
    target_ts = pd.Timestamp(target_date_str)
    indices = sampler.get_indices_by_date(target_ts)
    
    if len(indices) == 0:
        print(f"[Warning] 日期 {target_date_str} 在数据中没有交易记录 (可能是非交易日)。")
        return None, None
    
    # 4. 提取数据
    # data_np shape: (N, 30, F)
    data_np, _ = ds[indices]
    
    # 5. 获取 Instrument Codes
    # 直接使用 sampler.subset_index (Dataset.py 修改后的新特性)
    instruments = sampler.subset_index[indices].get_level_values('instrument').to_numpy()
    
    # 6. NaN 过滤 (必须过滤，否则 BatchNorm 会报错)
    # 检查每个样本序列的起始点是否有 NaN
    nan_mask = np.isnan(data_np[:, 0, :]).any(axis=1)
    valid_mask = ~nan_mask
    
    valid_data_np = data_np[valid_mask]
    valid_instruments = instruments[valid_mask]
    
    if len(valid_data_np) == 0:
        print("[Warning] 经过 NaN 过滤后无有效股票数据。")
        return None, None
        
    print(f"    有效样本数: {len(valid_data_np)} (原始: {len(data_np)})")
    
    # 转 Tensor
    feature_tensor = torch.from_numpy(valid_data_np).float()
    
    return feature_tensor, valid_instruments

def run_inference(feature_tensor, instruments, model_groups):
    """
    执行并行推理
    """
    print(f">>> 开始模型推理 (Device: {DEVICE})...")
    
    # 结果容器: {factor_name: np.array(scores)}
    all_scores = {}
    
    input_tensor = feature_tensor.to(DEVICE)
    
    # 按架构组遍历
    for (hidden_size, num_factor), task_list in model_groups.items():
        total_tasks = len(task_list)
        
        # 按 Batch 加载模型 (避免显存溢出)
        for i in range(0, total_tasks, MAX_MODELS_IN_BATCH):
            batch_tasks = task_list[i : i + MAX_MODELS_IN_BATCH]
            models = []
            
            # 加载模型
            for task in batch_tasks:
                try:
                    m = build_model_structure(hidden_size, num_factor)
                    state_dict = torch.load(task['ckpt_path'], map_location='cpu')
                    m.load_state_dict(state_dict)
                    m.to(DEVICE)
                    m.eval()
                    models.append(m)
                except Exception as e:
                    print(f"    [Error] 模型加载失败 {task['factor_name']}: {e}")
                    models.append(None)
            
            # 批量推理
            with torch.no_grad():
                for idx, model in enumerate(models):
                    if model is None: continue
                    
                    pred = model.prediction(input_tensor) # (N, 1)
                    score = pred.cpu().squeeze().numpy()
                    
                    factor_name = batch_tasks[idx]['factor_name']
                    all_scores[factor_name] = score
            
            # 清理显存
            del models
            torch.cuda.empty_cache()
            
    return all_scores

def save_daily_factors(target_date_str, instruments, all_scores):
    """
    保存结果到 Hive 分区
    输出路径: cfg.L4_PLATINUM_FACTORVAE_DIR/dt=YYYY-MM-DD/factors.parquet
    """
    if not all_scores:
        return

    print(f">>> 保存结果...")
    
    # 构建 DataFrame
    # trade_date 用于 DataFrame 内容，dt 用于 Hive 分区
    current_date = date.fromisoformat(target_date_str)
    current_datetime = datetime.strptime(target_date_str, '%Y-%m-%d')

    data_dict = {
        cfg_fvae.STOCK_COL: instruments, # stock_code
        cfg_fvae.DATE_COL: [current_datetime] * len(instruments), # Datetime 类型
        'dt': [current_date] * len(instruments) # Date 类型
    }
    # 加入因子列
    data_dict.update(all_scores)
    
    df = pl.DataFrame(data_dict)

    df = df.with_columns(
        pl.col(cfg_fvae.DATE_COL).cast(pl.Datetime),
        pl.col(cfg_fvae.STOCK_COL).cast(pl.String),
        cs.float().cast(pl.Float64),
        pl.col('dt').cast(pl.Date)
    )
    
    # 目标路径
    output_dir = cfg_data.L4_PLATINUM_FACTORVAE_DIR
    os.makedirs(output_dir, exist_ok=True)
    
    # 使用 PartitionByKey 写入 (覆盖模式)
    # 注意: 如果该日期已存在，这种写入通常会生成新文件而不是覆盖旧文件(append模式)
    # 为了保证幂等性（Idempotency），建议先删除当天的分区文件夹
    
    target_partition_dir = os.path.join(output_dir, f"dt={target_date_str}")
    if os.path.exists(target_partition_dir):
        import shutil
        print(f"    清理旧数据: {target_partition_dir}")
        shutil.rmtree(target_partition_dir)
        
    df.write_parquet(
        os.path.join(output_dir), # Base dir
        partition_by=['dt'],
        compression='zstd'
    )
    print(f"    成功写入: {target_partition_dir}")

# ================= 主函数 =================
def main(force_full_run: bool = False):
    print(f"=== FactorVAE Auto Update Pipeline ===")
    
    # 1. 定义源目录(时间基准) 和 目标目录(已有结果)
    # 源目录: L1 日线数据 (L1_BRONZE_DAILY_DIR)
    # 目标目录: FactorVAE 输出目录 (L4_PLATINUM_FACTORVAE_DIR)
    source_dir = cfg_data.L1_BRONZE_DAILY_DIR
    target_dir = cfg_fvae.L4_PLATINUM_FACTORVAE_DIR
    
    print(f"Source Dir (Clock): {source_dir}")
    print(f"Target Dir (Check): {target_dir}")

    # 2. 自动计算需要处理的日期
    # 使用 engines.expression_engine 中的复用逻辑
    _, dates_to_process = get_dates_to_process(
        force_full_run=force_full_run,
        source_dir=source_dir,
        target_dir=target_dir
    )
    
    if not dates_to_process:
        print("所有日期已是最新，无需更新。")
        return
        
    # 过滤 TEST_START 之前的日期
    test_start_date = datetime.strptime(cfg_fvae.TEST_END, '%Y-%m-%d').date()
    # 保留 >= TEST_START 的日期
    dates_to_process = [d for d in dates_to_process if d >= test_start_date]

    print(f">>> 共发现 {len(dates_to_process)} 个日期需要处理。")
    print(f">>> 日期范围: {dates_to_process[0]} ~ {dates_to_process[-1]}")

    # 3. 加载模型 (只加载一次)
    model_groups = scan_model_groups()
    if not model_groups:
        print("[Error] 未找到模型文件，退出。")
        return

    # 4. 循环处理每一天
    # 虽然效率不如 batch 处理高，但对于每日增量更新(通常只有1天)是最稳健的
    # 且 FactorVAE 需要 60 天的回溯窗口，按日处理逻辑最清晰
    for idx, target_date_obj in enumerate(dates_to_process):
        target_date_str = str(target_date_obj)
        print(f"\nProcessing [{idx+1}/{len(dates_to_process)}]: {target_date_str}")
        
        # A. 加载数据 (含 Lookback Buffer)
        df_pd = load_l4_data(target_date_str)
        if df_pd is None:
            continue

        # B. 构建 Tensor
        feature_tensor, instruments = prepare_tensor_for_inference(df_pd, target_date_str)
        if feature_tensor is None:
            continue

        # C. 推理
        scores_dict = run_inference(feature_tensor, instruments, model_groups)

        # D. 保存
        save_daily_factors(target_date_str, instruments, scores_dict)
        
        # E. 内存清理
        del df_pd, feature_tensor, instruments, scores_dict
        gc.collect()
    
    print("\n=== All Tasks Completed ===")

if __name__ == '__main__':
    main()