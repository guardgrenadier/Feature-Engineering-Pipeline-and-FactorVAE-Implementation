import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
import warnings

# 引入项目配置
import FactorVAE_config as cfg

# -----------------------------------------------------------------------------
# 配置
# -----------------------------------------------------------------------------
warnings.filterwarnings('ignore')
plt.switch_backend('Agg') # 服务器端绘图，不显示窗口
plt.style.use('seaborn-v0_8-whitegrid') # 绘图风格

def get_task_info(folder_name):
    """从文件夹名解析简要信息用于标题"""
    # 假设格式: Label_SeedXX_...
    try:
        parts = folder_name.split('_')
        # 简单拼接前几个字段作为标题，防止标题太长
        # 例如: cs_zscore_return_20d_Seed0
        return "_".join(parts[:5]) 
    except:
        return folder_name

def process_single_task(task_dir, folder_name):
    """
    读取 test_ic_history.csv，在一张图上绘制 IC 和 IR 双曲线
    """
    csv_path = os.path.join(task_dir, "test_ic_history.csv")
    
    if not os.path.exists(csv_path):
        return

    # 1. 读取与计算
    try:
        df = pd.read_csv(csv_path, index_col=0)
    except Exception as e:
        print(f"Error reading {csv_path}: {e}")
        return

    # 筛选 epoch 列
    epoch_cols = [c for c in df.columns if str(c).startswith('ic_epoch_')]
    if not epoch_cols:
        return

    # 计算指标
    mu = df[epoch_cols].mean()       # IC
    sigma = df[epoch_cols].std()     # Std
    ir_series = mu / (sigma + 1e-9)  # IR

    # 整理为 DataFrame
    data = []
    for col in epoch_cols:
        try:
            epoch_num = int(col.split('_')[-1])
            data.append({
                'epoch': epoch_num,
                'ic': mu[col],
                'ir': ir_series[col]
            })
        except:
            continue
            
    if not data: return

    df_plot = pd.DataFrame(data).sort_values('epoch')

    # 找到最优值
    best_ic_row = df_plot.loc[df_plot['ic'].idxmax()]
    best_ir_row = df_plot.loc[df_plot['ir'].idxmax()]
    
    best_ic_epoch = int(best_ic_row['epoch'])
    best_ir_epoch = int(best_ir_row['epoch'])

    # -------------------------------------------------------------------------
    # 2. 双轴绘图
    # -------------------------------------------------------------------------
    fig, ax1 = plt.subplots(figsize=(12, 6))

    title_str = get_task_info(folder_name)
    plt.title(f"Metrics Analysis: IC & IR\n{title_str}", fontsize=13, pad=10)

    # --- 绘制左轴 (Rank IC) ---
    color_ic = 'tab:blue'
    lns1 = ax1.plot(df_plot['epoch'], df_plot['ic'], color=color_ic, marker='.', linestyle='-', alpha=0.8, label='Rank IC (Left)')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Rank IC', color=color_ic, fontsize=11)
    ax1.tick_params(axis='y', labelcolor=color_ic)
    
    # 标记 Best IC
    ax1.axvline(x=best_ic_epoch, color=color_ic, linestyle='--', alpha=0.4)
    ax1.scatter([best_ic_epoch], [best_ic_row['ic']], color=color_ic, s=60, zorder=5)
    ax1.text(best_ic_epoch, best_ic_row['ic'], f" Best IC: {best_ic_row['ic']:.4f}", color=color_ic, fontsize=9, verticalalignment='bottom')

    # --- 绘制右轴 (IC IR) ---
    ax2 = ax1.twinx()  # 实例化共享 x 轴的第二个 axes
    color_ir = 'tab:orange'
    lns2 = ax2.plot(df_plot['epoch'], df_plot['ir'], color=color_ir, marker='.', linestyle='-', alpha=0.8, label='IC_IR (Right)')
    ax2.set_ylabel('IC_IR (Mean/Std)', color=color_ir, fontsize=11)
    ax2.tick_params(axis='y', labelcolor=color_ir)

    # 标记 Best IR
    if best_ir_epoch != best_ic_epoch:
        ax2.axvline(x=best_ir_epoch, color=color_ir, linestyle=':', alpha=0.6)
    ax2.scatter([best_ir_epoch], [best_ir_row['ir']], color=color_ir, s=60, zorder=5)
    ax2.text(best_ir_epoch, best_ir_row['ir'], f" Best IR: {best_ir_row['ir']:.4f}", color=color_ir, fontsize=9, verticalalignment='top')

    # --- 合并图例 ---
    # 由于使用了 twinx，直接 plt.legend() 只能显示一个，需要手动合并
    lns = lns1 + lns2
    labs = [l.get_label() for l in lns]
    ax1.legend(lns, labs, loc='best', frameon=True)

    ax1.grid(True, linestyle='--', alpha=0.3)

    # 3. 保存
    save_path = os.path.join(task_dir, "test_metrics_combined.png")
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close()

def main():
    results_dir = cfg.TEST_RESULT_DIR
    
    if not os.path.exists(results_dir):
        print(f"Results directory not found: {results_dir}")
        return

    task_folders = sorted([f for f in os.listdir(results_dir) if os.path.isdir(os.path.join(results_dir, f))])
    
    print(f">>> Found {len(task_folders)} tasks. Generating Dual-Axis plots...")

    for folder in tqdm(task_folders):
        task_dir = os.path.join(results_dir, folder)
        process_single_task(task_dir, folder)

    print("\n>>> Done. Check 'test_metrics_combined.png' in each task folder.")

if __name__ == "__main__":
    main()