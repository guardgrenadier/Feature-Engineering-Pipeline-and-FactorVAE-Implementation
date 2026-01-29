import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, TensorDataset
import polars as pl
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from tqdm.auto import tqdm
import argparse
from module import FactorVAE, FeatureExtractor, FactorDecoder, FactorEncoder, FactorPredictor, AlphaLayer, BetaLayer
from h5_dataset import init_h5_dataloader
from train_model import train, validate
from utils import set_seed, DataArgument
import wandb
import pickle
import FactorVAE_config as cfg
import gc 


def plot_metrics(history, save_dir, label_name):
    """
    绘制 Loss 和 IC 曲线
    history: 字典，包含 train_loss, valid_loss, train_ic, valid_ic, test_ic_data(list of tuples)
    """
    epochs = range(1, len(history['train_loss']) + 1)

    # --- 1. Plot Loss ---
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history['train_loss'], label='Train Loss', color='blue', alpha=0.7)
    plt.plot(epochs, history['valid_loss'], label='Valid Loss', color='orange', alpha=0.7)
    plt.title(f'Loss Curve - {label_name}')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.savefig(os.path.join(save_dir, f'{label_name}_seed{cfg.SEED}_loss_curve.png'))
    plt.close()

    # --- 2. Plot Rank IC ---
    plt.figure(figsize=(10, 6))
    
    # 绘制 Train 和 Valid (每个 epoch 都有)
    plt.plot(epochs, history['train_ic'], label='Train IC', color='blue', linestyle='--', alpha=0.5)
    plt.plot(epochs, history['valid_ic'], label='Valid IC', color='green', linewidth=1.5)
    
    # 绘制 Test IC (稀疏数据)
    # test_ic_data 结构: [(epoch_idx, ic_value), ...]
    test_data = history['test_ic_data']
    if test_data:
        test_x, test_y = zip(*test_data)
        # 使用 scatter 画点，plot 画线连接
        plt.plot(test_x, test_y, label='Test IC', color='red', marker='o', linestyle='-', linewidth=1.5)
    
    plt.title(f'Rank IC Curve - {label_name}')
    plt.xlabel('Epochs')
    plt.ylabel('Rank IC')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.savefig(os.path.join(save_dir, f'{label_name}_seed{cfg.SEED}_ic_curve.png'))
    plt.close()
    
    print(f">>> 图表已保存至: {save_dir}")

def run_single_task():
    """
    执行单个训练任务。
    此时 cfg 模块中的参数已经被外层循环覆盖为当前任务的特定参数。
    """
    # 1. 基础设置
    set_seed(cfg.SEED)

    # 自动根据 LABEL 推断 label_relative_index
    try:
        # cfg.LABEL 是当前任务的目标列名 (e.g. 'cs_zscore_return_5d')
        label_relative_index = cfg.LABEL_COLUMNS.index(cfg.LABEL)
    except ValueError:
        raise ValueError(f"错误: 标签 '{cfg.LABEL}' 未在 cfg.LABEL_COLUMNS 中找到，请检查配置文件。")
    
    print(f"\n=======================================================")
    print(f"执行任务 -> Label: {cfg.LABEL} (Index: {label_relative_index}) | Seed: {cfg.SEED}")
    print(f"=======================================================")

    # 创建保存目录
    os.makedirs(cfg.MODEL_SAVE_DIR, exist_ok=True)
    os.makedirs(cfg.RESULTS_DIR, exist_ok=True)

    # 智能构建实验目录 
    # 格式: Label_Seed_H{Hidden}_F{Factor}_Rec{}_KL{}_Ort{}_Pre{}
    task_folder_name = (
        f"{cfg.LABEL}_Seed{cfg.SEED}_"
        f"H{cfg.HIDDEN_SIZE}_F{cfg.NUM_FACTOR}_"
        f"Rec{cfg.RECONSTRUCTION_LOSS}_KL{cfg.KL_DIVERGENCE}_"
        f"Ort{cfg.ORTHO_LOSS}_Pre{cfg.PREDICTION_LOSS}"
    )
    
    # 最终保存路径：RESULTS_DIR / task_folder_name
    current_task_dir = os.path.join(cfg.RESULTS_DIR, task_folder_name)
    os.makedirs(current_task_dir, exist_ok=True)
    
    # 2. 构造数据路径 
    # 需确保文件名格式与 make_cross_section_dataset.py 生成的一致
    filename_suffix = f"{len(cfg.FEATURE_COLUMNS)}feat_{len(cfg.LABEL_COLUMNS)}label_seq{cfg.SEQ_LEN}"
    
    train_h5_path = os.path.join(cfg.MATERIALIZED_DATASET_DIR, f"train_{filename_suffix}_{cfg.TRAIN_START}_{cfg.TRAIN_END}.h5")
    valid_h5_path = os.path.join(cfg.MATERIALIZED_DATASET_DIR, f"valid_{filename_suffix}_{cfg.VALID_START}_{cfg.VALID_END}.h5")
    test_h5_path  = os.path.join(cfg.MATERIALIZED_DATASET_DIR, f"test_{filename_suffix}_{cfg.TEST_START}_{cfg.TEST_END}.h5")

    # 3. 初始化 DataLoader
    print(">>> Loading Datasets...")
    # Train: Shuffle=True, 限制每个epoch的天数
    train_loader = init_h5_dataloader(
        train_h5_path, shuffle=True, num_workers=cfg.NUM_WORKERS,
        num_days_per_epoch=cfg.NUM_DAYS_PER_EPOCH, 
    )
    # Valid & Test: Shuffle=False, 跑完所有数据 (num_days 设大)
    #valid_loader = init_h5_dataloader(
    #    valid_h5_path, shuffle=False, num_workers=cfg.NUM_WORKERS,
    #    num_days_per_epoch=10000, 
    #)
    test_loader = init_h5_dataloader(
        test_h5_path, shuffle=False, num_workers=cfg.NUM_WORKERS,
        num_days_per_epoch=10000, 
    )

    # 4. create model
    feature_extractor = FeatureExtractor(num_latent=cfg.NUM_LATENT, hidden_size=cfg.HIDDEN_SIZE)
    factor_encoder = FactorEncoder(num_factors=cfg.NUM_FACTOR, num_portfolio=cfg.NUM_PORTFOLIO, hidden_size=cfg.HIDDEN_SIZE)
    alpha_layer = AlphaLayer(cfg.HIDDEN_SIZE)
    beta_layer = BetaLayer(cfg.HIDDEN_SIZE, cfg.NUM_FACTOR)
    factor_decoder = FactorDecoder(alpha_layer, beta_layer)
    factor_predictor = FactorPredictor(cfg.HIDDEN_SIZE, cfg.NUM_FACTOR)
    factorVAE = FactorVAE(feature_extractor, factor_encoder, factor_decoder, factor_predictor,
                          cfg.RECONSTRUCTION_LOSS, cfg.KL_DIVERGENCE, cfg.ORTHO_LOSS, cfg.PREDICTION_LOSS)
    
    # optimizer
    optimizer = optim.Adam(factorVAE.parameters(), lr=cfg.LR)
    total_steps = len(train_loader) * cfg.NUM_EPOCHS
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"*************** Using {device} ***************")
        
    factorVAE.to(device)

    if cfg.WANDB_ENABLE:
        # group 用于将不同 label 但相同 seed 的实验归类
        wandb.init(
            project="FactorVAE_MultiTasks", 
            name=f"{cfg.LABEL}_seed{cfg.SEED}",
            group=cfg.SEED, 
            config={k: v for k, v in vars(cfg).items() if not k.startswith('__')},
            reinit=True # 允许在同一进程中多次 init
        )


    # 6. 训练状态记录
    history = {
        'train_loss': [], 'valid_loss': [],
        'train_ic': [], 'valid_ic': [],
        'test_ic_data': [] # 存储 (epoch, ic_value) 元组，因为它是稀疏的
    }

    best_valid_ic = -1.0
    patience_counter = 0
    #best_model_path = os.path.join(cfg.MODEL_SAVE_DIR, f'seed_{cfg.SEED}_{cfg.LABEL}_best.pt')

    print(f"\n>>> 开始训练 (Max Epochs: {cfg.NUM_EPOCHS}, Patience: {cfg.PATIENCE})...")

    # Start Trainig
    for epoch in tqdm(range(cfg.NUM_EPOCHS)):
        current_epoch_num = epoch + 1

        train_loss, train_ic = train(factorVAE, train_loader, optimizer, None,
                                     target_label_idx=label_relative_index, num_features=cfg.NUM_FEATURES)
        #val_loss, val_ic = validate(factorVAE, test_loader,
        #                            target_label_idx=label_relative_index, num_features=cfg.NUM_FEATURES)

        val_loss, val_ic = 0, 0

        # 记录常规数据
        history['train_loss'].append(train_loss)
        history['valid_loss'].append(val_loss)
        history['train_ic'].append(train_ic)
        history['valid_ic'].append(val_ic)

        # Test ic (每5个epoch一次)
        test_ic_str = "Skipped"
        test_ic_val = None
        #if current_epoch_num % cfg.TEST_IC_INTERVAL == 0:
            # 复用 validate_epoch 逻辑，只取 IC
            #_, test_ic_val = validate(factorVAE, test_loader)
            #test_ic_str = f"{test_ic_val:.4f}"
            #history['test_ic_data'].append((current_epoch_num, test_ic_val))

        # 打印日志
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {current_epoch_num}/{cfg.NUM_EPOCHS} | "
            f"Loss(T/V): {train_loss:.4f}/{val_loss:.4f} | "
            f"IC(T/V/Test): {train_ic:.4f}/{val_ic:.4f}/{test_ic_str} | "
            f"Patience: {patience_counter}/{cfg.PATIENCE}")
        
        # WandB Log
        if cfg.WANDB_ENABLE:
            log_dict = {
                "Train Loss": train_loss, "Valid Loss": val_loss,
                "Train IC": train_ic, "Valid IC": val_ic,
                "Learning Rate": current_lr
            }
            if test_ic_val is not None:
                log_dict["Test IC"] = test_ic_val
            wandb.log(log_dict)

        '''
        ### ====== 早停逻辑 (基于 Valid IC) ======
        if val_ic > best_valid_ic:
            best_valid_ic = val_ic
            patience_counter = 0
            torch.save(factorVAE.state_dict(), best_model_path)
            print(f"  --> Valid IC 提升! 模型已保存。")
        else:
            patience_counter += 1
        
        if patience_counter >= cfg.PATIENCE:
            print(f"\n>>> 早停触发！Valid IC 连续 {cfg.PATIENCE} 个 Epoch 未提升。")
            break
        '''
        if current_epoch_num % cfg.AUTOSAVE_EPOCH == 0:
            model_path = os.path.join(current_task_dir, f'seed_{cfg.SEED}_{cfg.LABEL}_epoch_{current_epoch_num}.pt')
            torch.save(factorVAE.state_dict(), model_path)

    # 7. 结束工作
    print("\n训练结束。正在绘制结果...")
    plot_metrics(history, current_task_dir, cfg.LABEL)
    
    if cfg.WANDB_ENABLE:
        wandb.finish()

     # 清理显存
    del factorVAE, optimizer, scheduler, train_loader, valid_loader, test_loader
    torch.cuda.empty_cache()
    gc.collect()


def main():
    """
    主入口：遍历 TASK_LIST，依次执行实验
    """
    # 检查任务列表是否存在
    if not hasattr(cfg, 'TASK_LIST') or not cfg.TASK_LIST:
        print("Warning: cfg.TASK_LIST is empty or not defined. Running default config only.")
        task_list = [{}] # 跑一个空的，相当于只用默认参数
    else:
        task_list = cfg.TASK_LIST

    total_tasks = len(task_list)
    print(f"检测到 {total_tasks} 个待执行任务...")

    for i, task_config in enumerate(task_list):
        print(f"\n#######################################################")
        print(f"###  Starting Task Batch {i+1}/{total_tasks}")
        print(f"#######################################################")
        
        # --- 核心逻辑：覆盖 Config 参数 ---
        # 遍历字典，将 key-value 设置到 cfg 模块中
        # 这样 run_single_task 就会使用新的参数
        for param_key, param_value in task_config.items():
            if hasattr(cfg, param_key):
                setattr(cfg, param_key, param_value)
            else:
                print(f"Warning: Task config key '{param_key}' not found in default config.")
                # 也可以选择 setattr(cfg, param_key, param_value) 强制添加

        # 执行当前配置的任务
        try:
            run_single_task()
        except Exception as e:
            print(f"Task {i+1} Failed with error:")
            print(e)
            import traceback
            traceback.print_exc()
            # 可以选择 continue 继续下一个任务，或者 break
            continue

    print("\n\nAll tasks completed.")


    
if __name__ == '__main__':
    main()
