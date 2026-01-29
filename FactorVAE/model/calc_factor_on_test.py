import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import polars as pl
import pandas as pd
import numpy as np
import os
import re
import gc
from tqdm.auto import tqdm
import glob
import argparse
from collections import defaultdict
# 引入项目模块
import FactorVAE_config as cfg
from module import FactorVAE, FeatureExtractor, FactorDecoder, FactorEncoder, FactorPredictor, AlphaLayer, BetaLayer
from h5_dataset import init_h5_dataloader
from utils import set_seed

# ================= 配置部分 =================
BATCH_SIZE = 1  # H5 Loader 必须为 1，因为内部已经是一个截面(Batch)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MAX_MODELS_IN_BATCH = 40
# ===========================================

def parse_config_from_folder(folder_name):
    """从文件夹名解析结构参数"""
    params = {}
    h_match = re.search(r'_H(\d+)_', folder_name)
    params['hidden_size'] = int(h_match.group(1)) if h_match else cfg.HIDDEN_SIZE
    f_match = re.search(r'_F(\d+)_', folder_name)
    params['num_factor'] = int(f_match.group(1)) if f_match else cfg.NUM_FACTOR
    return params

def build_model_structure(hidden_size, num_factor):
    """构建模型骨架"""
    feature_extractor = FeatureExtractor(num_latent=cfg.NUM_LATENT, hidden_size=hidden_size)
    factor_encoder = FactorEncoder(num_factors=num_factor, num_portfolio=cfg.NUM_PORTFOLIO, hidden_size=hidden_size)
    alpha_layer = AlphaLayer(hidden_size)
    beta_layer = BetaLayer(hidden_size, num_factor)
    factor_decoder = FactorDecoder(alpha_layer, beta_layer)
    factor_predictor = FactorPredictor(hidden_size, num_factor)
    
    model = FactorVAE(feature_extractor, factor_encoder, factor_decoder, factor_predictor)
    return model

def scan_all_checkpoints():
    """
    扫描所有任务文件夹，将模型按 (hidden_size, num_factor) 分组
    返回结构: 
    {
        (32, 48): [
            {'path': '...', 'out_name': '...'},
            {'path': '...', 'out_name': '...'}
        ],
        (64, 16): [...]
    }
    """
    groups = defaultdict(list)
    
    if not os.path.exists(cfg.SELECT_MODEL_DIR):
        print(f"找不到结果目录: {cfg.SELECT_MODEL_DIR}")
        return groups

    task_folders = [f for f in os.listdir(cfg.SELECT_MODEL_DIR) if os.path.isdir(os.path.join(cfg.SELECT_MODEL_DIR, f))]
    
    for task_folder in task_folders:
        task_path = os.path.join(cfg.SELECT_MODEL_DIR, task_folder)
        # 解析该文件夹的配置
        conf = parse_config_from_folder(task_folder)
        key = (conf['hidden_size'], conf['num_factor'])
        
        # 查找该文件夹下所有 .pt 文件
        pt_files = glob.glob(os.path.join(task_path, "*.pt"))
        
        for pt_file in pt_files:
            filename = os.path.basename(pt_file)
            epoch_match = re.search(r'epoch_(\d+)', filename)
            epoch_str = epoch_match.group(1) if epoch_match else "unknown"
            
            # 构造输出文件名
            out_filename = f"{task_folder}_epoch{epoch_str}.parquet"
            out_path = os.path.join(cfg.FACTOR_INFERENCE_DIR, out_filename)
            
            # 如果已经存在，跳过
            if os.path.exists(out_path):
                continue
                
            groups[key].append({
                'ckpt_path': pt_file,
                'out_path': out_path,
                'task_name': task_folder,
                'epoch': epoch_str
            })
            
    return groups

def run_group_inference(hidden_size, num_factor, task_list, dataloader):
    """
    对同一组架构的模型进行批量推理
    task_list: 包含多个模型信息的列表
    """
    total_tasks = len(task_list)
    print(f"\n>>> 正在处理架构 Group: Hidden={hidden_size}, Factor={num_factor} | 待处理模型数: {total_tasks}")
    
    # 1. 将任务按 MAX_MODELS_IN_BATCH 分块，避免一次加载太多撑爆显存
    # 例如有 45 个模型，分块为 [20, 20, 5]
    for i in range(0, total_tasks, MAX_MODELS_IN_BATCH):
        batch_tasks = task_list[i : i + MAX_MODELS_IN_BATCH]
        print(f"  > 执行批次 {i//MAX_MODELS_IN_BATCH + 1}: 并行推理 {len(batch_tasks)} 个模型...")
        
        # 2. 初始化这一批次的所有模型
        models = []
        result_buffers = [ {'dates': [], 'insts': [], 'scores': []} for _ in range(len(batch_tasks)) ]
        
        for task_info in batch_tasks:
            try:
                # 实例化
                m = build_model_structure(hidden_size, num_factor)
                # 加载权重
                state_dict = torch.load(task_info['ckpt_path'], map_location='cpu') # 先加载到CPU
                m.load_state_dict(state_dict)
                m.to(DEVICE)
                m.eval()
                models.append(m)
            except Exception as e:
                print(f"    [Error] 模型加载失败 {task_info['ckpt_path']}: {e}")
                models.append(None) # 占位，防止索引错乱

        # 3. 遍历数据 (只读一次！)
        num_features = len(cfg.FEATURE_COLUMNS)
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="  Scanning Data", leave=False):
                data_raw, (date_key, instruments) = batch
                
                # 数据切片 & 上传 GPU
                # data_raw: [Batch, Seq, Feat+Label]
                feature_data = data_raw[:, :, :num_features].to(DEVICE)
                
                inst_decoded = [x.decode('utf-8') if isinstance(x, bytes) else x for x in instruments]
                n_samples = len(inst_decoded)
                
                # 依次送入所有模型
                for idx, model in enumerate(models):
                    if model is None: continue
                    
                    # 推理
                    pred = model.prediction(feature_data) # [N, 1]
                    scores = pred.cpu().squeeze().numpy()
                    
                    # 存入对应 Buffer
                    # 扩展 date_key
                    result_buffers[idx]['dates'].extend([date_key] * n_samples)
                    result_buffers[idx]['insts'].extend(inst_decoded)
                    result_buffers[idx]['scores'].extend(scores)

        # 4. 保存这一批次的结果
        print("  > 保存结果中...")
        for idx, task_info in enumerate(batch_tasks):
            if models[idx] is None: continue
            
            buf = result_buffers[idx]
            if not buf['dates']:
                print(f"    [Warn] 无数据生成: {task_info['out_path']}")
                continue
                
            df = pl.DataFrame({
                "trade_date": buf['dates'],
                "stock_code": buf['insts'],
                "factor_value": buf['scores']
            })
            df = df.with_columns(pl.col("trade_date").str.to_date())
            df.write_parquet(task_info['out_path'])
            print(f"    Running -> Saved: {os.path.basename(task_info['out_path'])}")

        # 5. 清理显存
        del models
        del result_buffers
        torch.cuda.empty_cache()
        gc.collect()


def main():
    print(f"=======================================================")
    print(f"高性能并行推理模式 | Device: {DEVICE}")
    print(f"并行度 (Max Models/Batch): {MAX_MODELS_IN_BATCH}")
    print(f"=======================================================")
    
    os.makedirs(cfg.FACTOR_INFERENCE_DIR, exist_ok=True)
    
    # 1. 扫描并分组
    groups = scan_all_checkpoints()
    total_files = sum(len(v) for v in groups.values())
    print(f"共发现 {len(groups)} 种架构组合，合计 {total_files} 个待处理模型文件。")
    
    if total_files == 0:
        print("没有需要处理的文件。")
        return

    # 2. 准备数据加载器 (只初始化一次)
    filename_suffix = f"{len(cfg.FEATURE_COLUMNS)}feat_{len(cfg.LABEL_COLUMNS)}label_seq{cfg.SEQ_LEN}"
    test_h5_path  = os.path.join(cfg.MATERIALIZED_DATASET_DIR, f"test_{filename_suffix}_{cfg.TEST_START}_{cfg.TEST_END}.h5")
    
    print(f">>> 初始化公共 DataLoader: {test_h5_path}")
    test_loader = init_h5_dataloader(
        test_h5_path, shuffle=False, num_workers=cfg.NUM_WORKERS,
        num_days_per_epoch=100000 
    )
    
    if test_loader is None:
        raise ValueError("数据加载失败。")
        
    # 3. 按组处理
    # key 是 (hidden_size, num_factor)
    for (h_size, n_fact), task_list in groups.items():
        run_group_inference(h_size, n_fact, task_list, test_loader)
        
    print("\n=======================================================")
    print(f"全部完成！结果保存在: {cfg.FACTOR_INFERENCE_DIR}")

if __name__ == '__main__':
    main()