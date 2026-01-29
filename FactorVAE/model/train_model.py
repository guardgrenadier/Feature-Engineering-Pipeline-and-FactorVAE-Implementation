import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, TensorDataset
import pandas as pd
import numpy as np
import wandb
from tqdm.auto import tqdm
from scipy.stats import spearmanr

def train(factor_model, dataloader, optimizer, scheduler, target_label_idx, num_features):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    factor_model.to(device)
    factor_model.train()

    total_loss = 0
    total_ic = 0.0
    valid_ic_batches = 0

    with tqdm(total=len(dataloader), desc="Training", leave=False) as pbar:
        for char_with_label, _ in dataloader:
            # 特征: 前 num_features 列
            inputs = char_with_label[:, :, :num_features].to(device).float()

            # 标签: num_features + target_label_idx 列的最后一步
            # 维度变化: (N, Seq, 1) -> (N, 1)
            target_col = num_features + target_label_idx
            labels = char_with_label[:, -1, target_col].reshape(-1, 1).to(device).float()

            optimizer.zero_grad()

            # 1. Forward & Loss
            loss, reconstruction, factor_mu, factor_sigma, pred_mu, pred_sigma = factor_model(inputs, labels)

            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

            # 2. 记录 Loss
            total_loss += loss.item()
            
            # 3. 计算 Rank_IC (利用 pred_mu)
            factor_model.eval()
            with torch.no_grad():
                preds = factor_model.prediction(inputs)
            factor_model.train() # 立即切回训练模式，保留梯度图状态

            # detach 切断梯度，转 CPU numpy
            pred_score = preds.detach().cpu().numpy().flatten()
            true_label = labels.detach().cpu().numpy().flatten()
            
            if len(pred_score) > 1:
                ic, _ = spearmanr(pred_score, true_label)
                if not np.isnan(ic):
                    total_ic += ic
                    valid_ic_batches += 1

            pbar.set_postfix({'loss': loss.item(), 'ic': ic if len(pred_score)>1 else 0})
            pbar.update(1)

    avg_loss = total_loss / len(dataloader)
    avg_ic = total_ic / valid_ic_batches if valid_ic_batches > 0 else 0.0
    return avg_loss, avg_ic


@torch.no_grad()
def validate(factor_model, dataloader, target_label_idx, num_features):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    factor_model.to(device)
    factor_model.eval()

    total_loss = 0
    total_ic = 0.0
    valid_ic_batches = 0

    with tqdm(total=len(dataloader), desc="Validation", leave=False) as pbar:
        for char_with_label, _  in dataloader:
            # 特征: 前 num_features 列
            inputs = char_with_label[:, :, :num_features].to(device).float()

            # 标签: num_features + target_label_idx 列的最后一步
            # 维度变化: (N, Seq, 1) -> (N, 1)
            target_col = num_features + target_label_idx
            labels = char_with_label[:, -1, target_col].reshape(-1, 1).to(device).float()
            
            loss, _, _, _, _, _ = factor_model(inputs, labels)
            total_loss += loss.item() 

            # Predict (计算 IC)
            # 严谨验证：使用 model.prediction (不给 label)
            preds = factor_model.prediction(inputs) 
            
            pred_score = preds.detach().cpu().numpy().flatten()
            true_label = labels.cpu().numpy().flatten()
        
        # Calc Rank_IC
        ic, _ = spearmanr(pred_score, true_label)
        if not np.isnan(ic):
            total_ic += ic
            valid_ic_batches += 1

        pbar.update(1)
        
    avg_loss = total_loss / len(dataloader)
    avg_ic = total_ic / valid_ic_batches if valid_ic_batches > 0 else 0.0
    return avg_loss, avg_ic

'''
@torch.no_grad()
def test(factor_model, dataloader):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    factor_model.to(device)
    factor_model.eval()
    total_loss = 0
    with tqdm(total=len(dataloader), desc="Validation") as pbar:
        for char_with_label, _  in dataloader:
            char = char_with_label[:,:,:-1]
            returns = char_with_label[:,:,-1]
            
            inputs = char.to(device)
            labels = returns[:,-1].reshape(-1,1).to(device)
            inputs = inputs.float()
            labels = labels.float()
            
            loss, _, _, _, _, _ = factor_model(inputs, labels)
            total_loss += loss.item() * inputs.size(0)
            pbar.update(1)
    avg_loss = total_loss / len(dataloader)
    return avg_loss
'''