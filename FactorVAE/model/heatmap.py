import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm.auto import tqdm
import warnings

# 引入项目配置
import FactorVAE_config as cfg

# -----------------------------------------------------------------------------
# 1.在此处配置要画图的任务和Epoch
# -----------------------------------------------------------------------------
# 格式：包含定义文件夹所需的模型参数,以及 'EPOCH' 列表
HEATMAP_TASKS = [
    {
        'SEED': 42,
        'LABEL': 'mvneu_cs_zscore_return_20d',
        'HIDDEN_SIZE': 32,
        'NUM_FACTOR': 48,
        'RECONSTRUCTION_LOSS': 1,
        'KL_DIVERGENCE': 1,
        'ORTHO_LOSS': 0,
        'PREDICTION_LOSS': 0,
        'EPOCH': [13,17,27,45,48],
    },
    {
        'SEED': 42,
        'LABEL': 'mvneu_cs_zscore_return_20d',
        'HIDDEN_SIZE': 48,
        'NUM_FACTOR': 16,
        'RECONSTRUCTION_LOSS': 1,
        'KL_DIVERGENCE': 1,
        'ORTHO_LOSS': 1,
        'PREDICTION_LOSS': 2,
        'EPOCH': [13,17,27,45,48],
    },
    {
        'SEED': 42,
        'LABEL': 'mvneu_cs_zscore_return_20d',
        'HIDDEN_SIZE': 48,
        'NUM_FACTOR': 16,
        'RECONSTRUCTION_LOSS': 1,
        'KL_DIVERGENCE': 1,
        'ORTHO_LOSS': 1,
        'PREDICTION_LOSS': 5,
        'EPOCH': [13,17,27,42,45,48],
    },
    {
        'SEED': 0,
        'LABEL': 'mvneu_cs_zscore_return_10d',
        'HIDDEN_SIZE': 48,
        'NUM_FACTOR': 16,
        'RECONSTRUCTION_LOSS': 1,
        'KL_DIVERGENCE': 1,
        'ORTHO_LOSS': 1,
        'PREDICTION_LOSS': 2,
        'EPOCH': [],
    },
    {
        'SEED': 0,
        'LABEL': 'mvneu_cs_zscore_return_10d',
        'HIDDEN_SIZE': 48,
        'NUM_FACTOR': 16,
        'RECONSTRUCTION_LOSS': 1,
        'KL_DIVERGENCE': 1,
        'ORTHO_LOSS': 1,
        'PREDICTION_LOSS': 5,
        'EPOCH': [],
    },
    {
        'SEED': 42,
        'LABEL': 'mvneu_cs_zscore_return_10d',
        'HIDDEN_SIZE': 48,
        'NUM_FACTOR': 16,
        'RECONSTRUCTION_LOSS': 1,
        'KL_DIVERGENCE': 1,
        'ORTHO_LOSS': 1,
        'PREDICTION_LOSS': 2,
        'EPOCH': [],
    },
        {
        'SEED': 42,
        'LABEL': 'mvneu_cs_zscore_return_10d',
        'HIDDEN_SIZE': 48,
        'NUM_FACTOR': 16,
        'RECONSTRUCTION_LOSS': 1,
        'KL_DIVERGENCE': 1,
        'ORTHO_LOSS': 1,
        'PREDICTION_LOSS': 5,
        'EPOCH': [],
    },
]
'''
    {
        'SEED': 0,
        'LABEL': 'mvneu_cs_zscore_return_20d',
        'HIDDEN_SIZE': 48,
        'NUM_FACTOR': 16,
        'RECONSTRUCTION_LOSS': 1,
        'KL_DIVERGENCE': 1,
        'ORTHO_LOSS': 1,
        'PREDICTION_LOSS': 5,
        'EPOCH': [8,9,11,12,16,24],
    },
    {
        'SEED': 0,
        'LABEL': 'mvneu_cs_zscore_return_20d',
        'HIDDEN_SIZE': 32,
        'NUM_FACTOR': 48,
        'RECONSTRUCTION_LOSS': 1,
        'KL_DIVERGENCE': 1,
        'ORTHO_LOSS': 0,
        'PREDICTION_LOSS': 0,
        'EPOCH': [22,24,36,39,43,47,59,88],
    },
    {
        'SEED': 0,
        'LABEL': 'mvneu_cs_zscore_return_20d',
        'HIDDEN_SIZE': 48,
        'NUM_FACTOR': 16,
        'RECONSTRUCTION_LOSS': 1,
        'KL_DIVERGENCE': 1,
        'ORTHO_LOSS': 1,
        'PREDICTION_LOSS': 2,
        'EPOCH': [9,11,16,24,39,44,],
    },
'''

# -----------------------------------------------------------------------------
# 全局设置
# -----------------------------------------------------------------------------
warnings.filterwarnings('ignore')
plt.switch_backend('Agg') 
plt.style.use('seaborn-v0_8-whitegrid')

def construct_folder_name(task_config):
    """根据配置字典构建文件夹名称"""
    label = task_config.get('LABEL')
    seed = task_config.get('SEED')
    hidden = task_config.get('HIDDEN_SIZE')
    factor = task_config.get('NUM_FACTOR')
    rec = task_config.get('RECONSTRUCTION_LOSS')
    kl = task_config.get('KL_DIVERGENCE')
    ort = task_config.get('ORTHO_LOSS')
    pre = task_config.get('PREDICTION_LOSS')
    
    if any(v is None for v in [label, seed, hidden, factor, rec, kl, ort, pre]):
        print(f"Error: Missing config parameters in task: {task_config}")
        return None

    folder_name = (
        f"{label}_Seed{seed}_"
        f"H{hidden}_F{factor}_"
        f"Rec{rec}_KL{kl}_"
        f"Ort{ort}_Pre{pre}"
    )
    return folder_name

def plot_monthly_heatmap(df, epoch, save_dir, label_name):
    """
    绘制并保存单张热力图,标题包含 IC 和 IR
    """
    col_name = f'ic_epoch_{epoch}'
    
    if col_name not in df.columns:
        print(f"  [Warning] Epoch {epoch} not found in CSV.")
        return

    # 1. 获取日频数据
    daily_ic = df[col_name]
    
    # --- 新增：计算指标 ---
    ic_mean = daily_ic.mean()
    ic_std = daily_ic.std()
    ic_ir = ic_mean / (ic_std + 1e-9)

    # 2. 数据重采样 (Daily -> Monthly)
    try:
        monthly_ic = daily_ic.resample('ME').mean()
    except ValueError:
        monthly_ic = daily_ic.resample('M').mean()

    # 3. 转换为透视表
    df_pivot = pd.DataFrame({
        'ic': monthly_ic, 
        'year': monthly_ic.index.year, 
        'month': monthly_ic.index.month
    })
    heatmap_data = df_pivot.pivot(index='year', columns='month', values='ic')

    if heatmap_data.empty:
        print(f"  [Warning] No data for heatmap (Epoch {epoch})")
        return

    # 4. 绘图
    plt.figure(figsize=(10, 6))
    
    sns.heatmap(heatmap_data, annot=True, fmt=".3f", cmap="RdYlGn", center=0, cbar_kws={'label': 'Rank IC'})
    
    # --- 修改：标题包含 IC 和 IR ---
    title_str = (
        f"Epoch {epoch} | IC: {ic_mean:.4f} | IR: {ic_ir:.4f}\n"
        f"{label_name}"
    )
    plt.title(title_str, fontsize=12, fontweight='bold', pad=15)
    
    plt.yticks(rotation=0) 
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, f"heatmap_epoch_{epoch}.png")
    plt.savefig(save_path, dpi=120)
    plt.close()

def process_single_task(task_config):
    folder_name = construct_folder_name(task_config)
    if not folder_name: return

    task_dir = os.path.join(cfg.TEST_RESULT_DIR, folder_name)
    if not os.path.exists(task_dir):
        print(f"\n[Skip] Folder not found: {folder_name}")
        return

    print(f"\n>>> Processing: {folder_name}")

    csv_path = os.path.join(task_dir, "test_ic_history.csv")
    if not os.path.exists(csv_path):
        print(f"  [Error] test_ic_history.csv not found.")
        return

    try:
        df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
    except Exception as e:
        print(f"  [Error] Failed to read CSV: {e}")
        return

    target_epochs = task_config.get('EPOCH', [])
    for epoch in tqdm(target_epochs, desc="  Generating Heatmaps", leave=False):
        plot_monthly_heatmap(df, epoch, task_dir, task_config['LABEL'])

    print(f"  Done. Generated {len(target_epochs)} heatmaps.")

def main():
    if not HEATMAP_TASKS:
        print("No tasks configured.")
        return

    print(f"Starting specific heatmap generation for {len(HEATMAP_TASKS)} tasks...")
    for config in HEATMAP_TASKS:
        process_single_task(config)
    print("\nAll specific heatmaps generated.")

if __name__ == "__main__":
    main()