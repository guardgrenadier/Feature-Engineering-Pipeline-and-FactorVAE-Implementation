import torch
import pandas as pd
import numpy as np
import os
import re
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm.auto import tqdm
import glob
import gc
import warnings

# 引入项目模块
import FactorVAE_config as cfg
from module import FactorVAE, FeatureExtractor, FactorEncoder, FactorDecoder, FactorPredictor, AlphaLayer, BetaLayer
from h5_dataset import init_h5_dataloader

# -----------------------------------------------------------------------------
# 配置
# -----------------------------------------------------------------------------
warnings.filterwarnings('ignore')
plt.switch_backend('Agg') 
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# === 关键参数：模型批处理大小 ===
# 每次只加载多少个模型到显存。H128模型建议设为 5-10，H32模型可以设为 20。
# 如果依然 OOM，请调小此数值 (例如 1 或 2)
MODEL_BATCH_SIZE = 20

print(f"🚀 Memory Safe Mode. Device: {DEVICE}. Model Batch Size: {MODEL_BATCH_SIZE}")

# -----------------------------------------------------------------------------
# 工具函数
# -----------------------------------------------------------------------------

def fast_rank_ic_gpu(preds, target):
    """
    GPU 并行计算 Rank IC
    """
    mask = ~torch.isnan(target.squeeze())
    if mask.sum() < 2:
        return torch.zeros(preds.shape[1], device=preds.device)
    
    p_safe = preds[mask]
    t_safe = target[mask]
    
    rank_pred = torch.argsort(torch.argsort(p_safe, dim=0), dim=0).float()
    rank_target = torch.argsort(torch.argsort(t_safe, dim=0), dim=0).float()
    
    rp_centered = rank_pred - rank_pred.mean(dim=0, keepdim=True)
    rt_centered = rank_target - rank_target.mean(dim=0, keepdim=True)
    
    numerator = (rp_centered * rt_centered).sum(dim=0)
    denom_p = (rp_centered ** 2).sum(dim=0).sqrt()
    denom_t = (rt_centered ** 2).sum(dim=0).sqrt()
    
    ic = numerator / (denom_p * denom_t + 1e-8)
    return ic

class InMemoryTestData:
    """
    一次性读入 CPU 内存 (System RAM)，而非 GPU 显存 (VRAM)。
    这样不会占用宝贵的 GPU 空间。
    """
    def __init__(self, dataloader):
        print(">>> Pre-loading Test Data into System RAM...")
        self.data_by_date = {} 
        self.dates = []
        
        for batch_data, identifiers in tqdm(dataloader, desc="Caching"):
            date_str = identifiers[0]
            # 保持在 CPU 上 (.float() 默认保留在 CPU 如果 batch_data 在 CPU)
            # 只有在推理那一刻才转入 GPU
            self.data_by_date[date_str] = batch_data.float() 
            self.dates.append(date_str)
        
        self.dates = sorted(list(set(self.dates)))
        print(f">>> Cached {len(self.dates)} days.")

    def get_data(self, date):
        return self.data_by_date[date]

# -----------------------------------------------------------------------------
# 核心逻辑修改：分批处理模型
# -----------------------------------------------------------------------------

def parse_task_params(folder_name):
    try:
        label_part = folder_name.split('_Seed')[0]
        rest_part = folder_name.split('_Seed')[1]
        params = {'label': label_part}
        patterns = {'seed': r'(\d+)_H', 'hidden_size': r'H(\d+)_F', 'num_factor': r'F(\d+)_Rec'}
        for key, pat in patterns.items():
            match = re.search(pat, rest_part)
            if match: params[key] = int(match.group(1))
        return params
    except:
        return None

def get_checkpoint_paths(task_dir):
    """只获取文件路径，不加载模型"""
    pattern = re.compile(r".*_epoch_(\d+)\.pt$")
    files = glob.glob(os.path.join(task_dir, "*.pt"))
    checkpoints = []
    for f in files:
        match = pattern.match(os.path.basename(f))
        if match: checkpoints.append((int(match.group(1)), f))
    checkpoints.sort(key=lambda x: x[0])
    return checkpoints

def load_model_instance(path, params):
    """加载单个模型实例到 GPU"""
    hidden_size = params['hidden_size']
    num_factor = params['num_factor']
    num_latent = cfg.NUM_FEATURES
    
    feature_extractor = FeatureExtractor(num_latent=num_latent, hidden_size=hidden_size)
    factor_encoder = FactorEncoder(num_factors=num_factor, num_portfolio=cfg.NUM_PORTFOLIO, hidden_size=hidden_size)
    alpha_layer = AlphaLayer(hidden_size)
    beta_layer = BetaLayer(hidden_size, num_factor)
    factor_decoder = FactorDecoder(alpha_layer, beta_layer)
    factor_predictor = FactorPredictor(hidden_size, num_factor)
    
    model = FactorVAE(feature_extractor, factor_encoder, factor_decoder, factor_predictor)
    
    state_dict = torch.load(path, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    return model

def process_model_chunk(chunk_checkpoints, params, cached_data, target_abs_idx):
    """
    处理一小批模型：加载 -> 推理所有日期 -> 卸载
    返回: {epoch: [ic_day1, ic_day2...]}
    """
    chunk_results = {epoch: [] for epoch, _ in chunk_checkpoints}
    chunk_models = []
    chunk_epochs = []

    # 1. 加载这一批模型
    for epoch, path in chunk_checkpoints:
        try:
            m = load_model_instance(path, params)
            chunk_models.append(m)
            chunk_epochs.append(epoch)
        except Exception as e:
            print(f"Warning: Failed to load {path}: {e}")
    
    if not chunk_models:
        return {}

    # 2. 遍历日期进行推理
    # 由于模型很少（比如5个），这里循环很快，且显存占用低
    with torch.no_grad():
        for date in cached_data.dates:
            # 数据上 GPU
            day_tensor = cached_data.get_data(date).to(DEVICE)
            
            if day_tensor.shape[0] < 2:
                # 样本太少，填 0
                for ep in chunk_epochs:
                    chunk_results[ep].append(0.0)
                continue

            inputs = day_tensor[:, :, :cfg.NUM_FEATURES]
            target = day_tensor[:, -1, target_abs_idx].reshape(-1, 1)

            # 批量推理
            preds = []
            for m in chunk_models:
                preds.append(m.prediction(inputs))
            
            pred_matrix = torch.cat(preds, dim=1) # (N, batch_size)
            
            # 计算 IC
            ics = fast_rank_ic_gpu(pred_matrix, target) # (batch_size,)
            ics_list = ics.tolist()
            
            for i, ep in enumerate(chunk_epochs):
                chunk_results[ep].append(ics_list[i])

    # 3. 关键：清理显存
    del chunk_models
    del pred_matrix
    del inputs
    del target
    del day_tensor
    # 强制 Python GC 和 CUDA 缓存清理
    gc.collect()
    torch.cuda.empty_cache()
    
    return chunk_results

def run_task_evaluation(task_dir, folder_name, cached_data):
    params = parse_task_params(folder_name)
    if not params: return

    print(f"\n[{folder_name}] Starting Evaluation...")
    
    try:
        label_col_idx = cfg.LABEL_COLUMNS.index(params['label'])
        target_abs_idx = cfg.NUM_FEATURES + label_col_idx
    except ValueError:
        print(f"  [Error] Label {params['label']} not found.")
        return

    # 获取所有 Checkpoints 路径
    checkpoints = get_checkpoint_paths(task_dir)
    if not checkpoints:
        print("  [Warning] No checkpoints found.")
        return
    
    print(f"  -> Found {len(checkpoints)} epochs. Processing in batches of {MODEL_BATCH_SIZE}...")
    
    # === 分块处理 ===
    final_results = {epoch: [] for epoch, _ in checkpoints} # 预占位
    
    # 进度条显示处理了多少批次
    num_chunks = (len(checkpoints) + MODEL_BATCH_SIZE - 1) // MODEL_BATCH_SIZE
    
    for i in tqdm(range(0, len(checkpoints), MODEL_BATCH_SIZE), total=num_chunks, desc="Model Batches"):
        # 取出一个切片
        chunk = checkpoints[i : i + MODEL_BATCH_SIZE]
        
        # 处理这个切片
        chunk_res = process_model_chunk(chunk, params, cached_data, target_abs_idx)
        
        # 合并结果
        for ep, ics in chunk_res.items():
            final_results[ep] = ics
            
    # 整理并保存
    # 检查是否有空结果
    if not any(final_results.values()):
        print("  No results computed.")
        return

    df_res = pd.DataFrame(final_results, index=pd.to_datetime(cached_data.dates))
    df_res.index.name = 'date'
    df_res.columns = [f'ic_epoch_{e}' for e in df_res.columns]
    
    df_res.to_csv(os.path.join(task_dir, "test_ic_history.csv"))
    
    # 绘图
    plot_analysis(df_res, task_dir, params)
    print(f"  [{folder_name}] Done.")

def plot_analysis(df_res, output_dir, params):
    mean_ics = df_res.mean()
    if mean_ics.empty: return

    epoch_nums = []
    ic_values = []
    for c in mean_ics.index:
        try:
            epoch_nums.append(int(c.split('_')[-1]))
            ic_values.append(mean_ics[c])
        except: pass
    
    if not epoch_nums: return

    sorted_pairs = sorted(zip(epoch_nums, ic_values))
    x, y = zip(*sorted_pairs)
    
    best_idx = np.argmax(y)
    best_epoch = x[best_idx]
    best_ic = y[best_idx]
    
    plt.figure(figsize=(10, 6))
    plt.plot(x, y, marker='.', color='b')
    plt.axvline(best_epoch, color='r', linestyle='--')
    plt.title(f"Test IC ({params['label']})\nBest: Ep{best_epoch}, IC={best_ic:.4f}")
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(output_dir, "test_ic_curve.png"))
    plt.close()

def main():
    # 1. Data Loader
    print(">>> Initializing H5 DataLoader...")
    filename_suffix = f"{len(cfg.FEATURE_COLUMNS)}feat_{len(cfg.LABEL_COLUMNS)}label_seq{cfg.SEQ_LEN}"
    test_h5_path  = os.path.join(cfg.MATERIALIZED_DATASET_DIR, f"test_{filename_suffix}_{cfg.TEST_START}_{cfg.TEST_END}.h5")
    
    if not os.path.exists(test_h5_path):
        print(f"File not found: {test_h5_path}")
        return

    raw_loader = init_h5_dataloader(
        test_h5_path, shuffle=False, num_workers=cfg.NUM_WORKERS, num_days_per_epoch=100000
    )
    
    # 2. Cache Data to CPU RAM
    cached_data = InMemoryTestData(raw_loader)
    
    # 3. Tasks
    if not os.path.exists(cfg.RESULTS_DIR):
        print(f"Results dir not found: {cfg.RESULTS_DIR}")
        return

    task_folders = sorted([f for f in os.listdir(cfg.RESULTS_DIR) if os.path.isdir(os.path.join(cfg.RESULTS_DIR, f))])
    
    print(f"\n>>> Found {len(task_folders)} tasks. Starting Memory-Safe Evaluation...\n")
    
    for folder in task_folders:
        task_dir = os.path.join(cfg.RESULTS_DIR, folder)
        if glob.glob(os.path.join(task_dir, "*.pt")):
            try:
                run_task_evaluation(task_dir, folder, cached_data)
            except Exception as e:
                print(f"Error in {folder}: {e}")
                # 如果发生严重错误（如OOM），强制清理
                torch.cuda.empty_cache()
                gc.collect()

    print("\n>>> All tasks finished.")

if __name__ == "__main__":
    main()