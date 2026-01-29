import torch
import pandas as pd
import numpy as np
import os
import glob
from tqdm.auto import tqdm
import argparse
import h5py
import os
from tqdm.auto import tqdm
import argparse
from module import FactorVAE, FeatureExtractor, FactorDecoder, FactorEncoder, FactorPredictor, AlphaLayer, BetaLayer
from train_model import train, validate
from utils import set_seed, DataArgument
import wandb
import FactorVAE_config as cfg
from h5_dataset import init_h5_dataloader, H5CrossSectionDataset


# 定义 HDF5 文件的位置 (与 main.py 一致)
OUTPUT_DIR = './factors/FactorVAE/'
MODEL_DIR = './FactorVAE/best_models/'
TEST_DATA_PATH = './FactorVAE/materialized_dataset/test_63feat_5label_seq30_2022-02-01_2025-08-31.h5'

label_map = {
    'return_1d': 0, 
    'return_5d': 1, 
    'return_10d': 2, 
    'return_15d': 3, 
    'return_20d': 4
}
label_list = list(label_map.keys())


def run_inference_single_model(model, dataloader, device):
    """
    使用模型进行推理，并返回一个 (datetime, instrument) 索引的因子 DataFrame。
    """
    model.eval() # 关键：设置为评估模式
    all_factor_dfs = []

    # 关键：不计算梯度
    with torch.no_grad():
        for batch_data, identifiers in tqdm(dataloader, desc="Calculating Factors"):
            if batch_data is None:
                continue

            # 1. 解包标识符
            date_key, instruments_np = identifiers
            
            # 2. 准备模型输入 (与 train_model.py 一致)
            char = batch_data[:, :, :-1].to(device).float()
            # labels = batch_data[:, :, -1].to(device).float() # 在推理时不需要
            
            # 3. 模型推理：获取因子暴露 (factor_mu)
            y_pred = model.prediction(char)
            
            # 4. 转移到 CPU 并转换为 NumPy
            factor_data_np = y_pred.cpu().numpy()
            
            # 5. (最佳实践) 立即构建 DataFrame
            daily_df = pd.DataFrame(
                factor_data_np,
                columns=['temp_colname']
            )
            # 解码 instruments (从 b'000001.SZ' 变为 '000001.SZ')
            daily_df['instrument'] = [x.decode('utf-8') for x in instruments_np]
            daily_df['datetime'] = pd.to_datetime(date_key)
            
            all_factor_dfs.append(daily_df)

    # 6. (最佳实践) 合并所有 DataFrame
    final_df = pd.concat(all_factor_dfs)
    final_df.rename(columns={'datetime': 'trade_date', 'instrument': 'stock_code'}, inplace=True)
    final_df = final_df.set_index(['trade_date', 'stock_code'])
    final_df = final_df.sort_index()
    
    return final_df


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. 找到所有模型文件
    model_paths = glob.glob(os.path.join(MODEL_DIR, "*.pt"))
    if not model_paths:
        print(f"错误: 在 {MODEL_DIR} 中未找到 .pt 文件。")
        return
    
    all_factors = []
    print(f"找到 {len(model_paths)} 个模型，开始加载测试集物化数据...")

    # 2. 准备 Dataloader 
    filename_suffix = f"{len(cfg.FEATURE_COLUMNS)}feat_{len(cfg.LABEL_COLUMNS)}label_seq{cfg.SEQ_LEN}"
    test_h5_path  = os.path.join(cfg.MATERIALIZED_DATASET_DIR, f"test_{filename_suffix}_{cfg.TEST_START}_{cfg.TEST_END}.h5")

    dataloader = init_h5_dataloader(
        test_h5_path,
        shuffle=False,  # <--- 关键：推理时绝不 shuffle
        num_workers=cfg.NUM_WORKERS,
        num_days_per_epoch=100000, # 计算所有天
        label_relative_index=0, # label_index 是 0 还是 1 不影响因子计算,用不到
        num_features=cfg.NUM_FEATURES
    )

    print("测试集数据加载完毕...")

    # 3. 初始化模型 (与 main.py 相同的模型结构)
    feature_extractor = FeatureExtractor(num_latent=cfg.NUM_LATENT, hidden_size=cfg.HIDDEN_SIZE)
    factor_encoder = FactorEncoder(num_factors=cfg.NUM_FACTOR, num_portfolio=cfg.NUM_PORTFOLIO, hidden_size=cfg.HIDDEN_SIZE)
    alpha_layer = AlphaLayer(cfg.HIDDEN_SIZE)
    beta_layer = BetaLayer(cfg.HIDDEN_SIZE, cfg.NUM_FACTOR)
    factor_decoder = FactorDecoder(alpha_layer, beta_layer)
    factor_predictor = FactorPredictor(cfg.HIDDEN_SIZE, cfg.NUM_FACTOR)
    model = FactorVAE(feature_extractor, factor_encoder, factor_decoder, factor_predictor)
    
    # 4. 循环加载模型权重
    for model_path in tqdm(model_paths, desc="Processing Models"):
        model_name = os.path.basename(model_path)
        
        # 解析文件名中的标签（'cs_zscore_return_5d' 等）
        label_name = None
        for key in cfg.LABEL_COLUMNS:
            if key in model_name:
                label_name = key
                break
        
        if label_name is None:
            print(f"跳过: 无法从文件名 {model_name} 中解析标签。")
            continue
            
        print(f"--- 正在处理模型: {model_name} (标签: {label_name}) ---")
        
        # 读取参数
        try:
            model.load_state_dict(torch.load(model_path, map_location=device))
            model.to(device)
        except Exception as e:
            print(f"加载模型{model_path}失败: {e}")
            return
    
        # 4. 运行推理
        factor_df = run_inference_single_model(model, dataloader, device)

        # 5. 重命名列
        factor_df.rename(columns={'temp_colname': f'FactorVAE_{label_name}_seed{args.seed}'}, inplace=True)
        all_factors.append(factor_df)
    
    # 6. 合并所有因子到一个 DataFrame
    if not all_factors:
        print("没有计算任何因子。")
        return
        
    final_factors_df = pd.concat(all_factors, axis=1)
    final_factors_df.reset_index(inplace=True)

    # 7. 存储为 Parquet
    save_path = os.path.join(OUTPUT_DIR, f"FactorVAE_factors_seed{args.seed}.parquet")
    final_factors_df.to_parquet(save_path, index=False, engine='pyarrow', compression='snappy')
    print(f"因子数据成功保存到: {save_path}，形状: {final_factors_df.shape}")
    print(final_factors_df.head())
    print(final_factors_df.tail())


if __name__ == "__main__":
    # 使用与 main.py 类似的参数
    parser = argparse.ArgumentParser(description='Run FactorVAE inference and save factors')
    
    # --- 推理特定参数 ---
    parser.add_argument('--model_path', type=str, default='./FactorVAE/best_models/return_1d_seqlen_30_seed_42.pt', help='Path to the trained .pt model file')
    parser.add_argument('--save_dir', type=str, default='./FactorVAE/factor_data', help='Directory to save factor parquet file')

    # --- 模型结构参数 (必须与训练时一致) ---
    parser.add_argument('--num_days_per_epoch', type=int, default=100, help='number of days (batches) per epoch')
    parser.add_argument('--seq_len', type=int, default=30, help='sequence length (must match HDF5 file)')
    parser.add_argument('--num_latent', type=int, default=51, help='number of variables (features)')
    parser.add_argument('--num_portfolio', type=int, default=128, help='number of stocks')
    parser.add_argument('--num_factor', type=int, default=48, help='number of factors')
    parser.add_argument('--hidden_size', type=int, default=32, help='hidden size')
    
    # --- Dataloader 参数 ---
    parser.add_argument('--num_workers', type=int, default=8, help='number of workers for dataloader')
    parser.add_argument('--seed', type=int, default=0, help='random seed')

    args = parser.parse_args()
    
    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)

    main(args)