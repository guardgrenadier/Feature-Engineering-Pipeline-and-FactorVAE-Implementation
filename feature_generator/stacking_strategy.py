import polars as pl
import pandas as pd
import numpy as np
import os
import glob
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.spatial.distance import squareform
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

# === 配置引用 ===
import config as cfg

# ================= 策略配置 =================
STRATEGY_CONFIG = {
    # 目标标签 (针对你的需求，这里设为 20d)
    'TARGET_LABEL': 'cs_zscore_return_1d', 
    'TARGET': 'return_1d',
    
    # 训练设置
    'TRAIN_WINDOW_MONTHS': 45,  # 过去 24 个月用于学习相关性结构和权重
    'PREDICT_WINDOW_MONTHS': 1, # 预测未来 1 个月
    'ROLLING_STEP_MONTHS': 1,
    
    # 聚类参数
    # 建议设为 None 让算法自动决定，或者设为因子数量的 1/2 到 1/3
    'MAX_CLUSTERS': 5,          
    
    # 回测时间段
    'START_DATE': '2025-10-01', 
    'END_DATE': '2025-11-30',
    
    # 结果保存
    'OUTPUT_DIR': './FactorVAE/strategy_results_cluster/'
}

# ================= 1. 数据加载 (复用高效逻辑) =================
def load_and_align_data():
    print(">>> 1. Loading Data for Cluster Stacking...")
    
    # A. 扫描 L5 因子
    print(f"    Scanning L5 Factors from: {cfg.L5_DIAMOND_FACTOR_DIR}")
    q_factors = pl.scan_parquet(os.path.join(cfg.L5_DIAMOND_FACTOR_DIR, "**/*.parquet"))
    
    # 自动识别因子列
    schema = q_factors.collect_schema()
    exclude_cols = {cfg.DATE_COL, cfg.STOCK_COL, 'dt', 'datetime', 'instrument'}
    factor_cols = [c for c in schema.names() if c not in exclude_cols]
    factor_cols = [c for c in factor_cols if STRATEGY_CONFIG['TARGET'] in c]
    print(f"    Detected {len(factor_cols)} factors.")
    
    # B. 扫描 L3 标签
    print(f"    Scanning L3 Labels from: {cfg.L3_GOLD_STOCK_LABEL_DIR}")
    q_labels = pl.scan_parquet(os.path.join(cfg.L3_GOLD_STOCK_LABEL_DIR, "**/*.parquet"))
    target_col = STRATEGY_CONFIG['TARGET_LABEL']
    
    # C. 合并
    q_merged = q_factors.join(
        q_labels.select([cfg.DATE_COL, cfg.STOCK_COL, target_col]),
        on=[cfg.DATE_COL, cfg.STOCK_COL],
        how="inner"
    )
    
    # D. 过滤时间 (只加载需要的数据)
    start_dt = datetime.strptime(STRATEGY_CONFIG['START_DATE'], '%Y-%m-%d')
    load_start_dt = start_dt - relativedelta(months=STRATEGY_CONFIG['TRAIN_WINDOW_MONTHS'] + 1)
    
    q_merged = q_merged.filter(pl.col(cfg.DATE_COL) >= load_start_dt.date())
    
    print("    Collecting into memory...")
    df = q_merged.collect().sort(cfg.DATE_COL)
    
    # 清洗
    df = df.fill_nan(None).drop_nulls()
    df = df.with_columns(pl.col(cfg.DATE_COL).cast(pl.Date))
    
    print(f"    Loaded Shape: {df.shape}")
    return df, factor_cols

# ================= 2. 聚类合成引擎 =================
class RollingClusterStacker:
    def __init__(self, df, factor_cols):
        self.df = df
        self.factor_cols = factor_cols
        self.target_col = STRATEGY_CONFIG['TARGET_LABEL']
        self.results = []
        self.effective_weights = [] # 记录原始因子的穿透权重
        
    def run(self):
        print(f"\n>>> 2. Starting Rolling Clustering & Synthesis...")
        
        start_date = datetime.strptime(STRATEGY_CONFIG['START_DATE'], '%Y-%m-%d').date()
        end_date = datetime.strptime(STRATEGY_CONFIG['END_DATE'], '%Y-%m-%d').date()
        current_date = start_date
        
        pbar = tqdm(total=(end_date.year - start_date.year)*12 + (end_date.month - start_date.month))
        
        while current_date <= end_date:
            # 1. 定义窗口
            test_start = current_date
            test_end = current_date + relativedelta(months=STRATEGY_CONFIG['PREDICT_WINDOW_MONTHS']) - timedelta(days=1)
            
            train_end = test_start - timedelta(days=1)
            train_start = test_start - relativedelta(months=STRATEGY_CONFIG['TRAIN_WINDOW_MONTHS'])
            
            pbar.set_description(f"Train: {train_start}~{train_end}")
            
            # 2. 切分数据
            train_mask = (pl.col(cfg.DATE_COL) >= train_start) & (pl.col(cfg.DATE_COL) <= train_end)
            test_mask = (pl.col(cfg.DATE_COL) >= test_start) & (pl.col(cfg.DATE_COL) <= test_end)
            
            # 这里转为 Pandas 处理，因为 Scipy/Sklearn 对 Pandas/Numpy 支持更好
            df_train = self.df.filter(train_mask).to_pandas()
            df_test = self.df.filter(test_mask).to_pandas()
            
            if len(df_train) == 0 or len(df_test) == 0:
                current_date += relativedelta(months=STRATEGY_CONFIG['ROLLING_STEP_MONTHS'])
                continue
                
            # ================= 核心算法开始 =================
            
            # Step A: 计算相关性与聚类
            X_train = df_train[self.factor_cols]
            y_train = df_train[self.target_col]
            X_test = df_test[self.factor_cols]
            
            # 1. Spearman 相关性 (处理非线性关系更稳健)
            corr_matrix = X_train.corr(method='spearman')
            # 2. 距离矩阵 (Distance = 1 - |Corr|)
            # 我们关心的是相关性的强度，负相关(-0.9)也是强相关，应聚在一起（虽然方向相反，但信息同源）
            # 不过 FactorVAE 输出通常都是正向的，所以直接 1 - Corr 也可以
            dist_matrix = 1 - np.abs(corr_matrix)
            dist_matrix = np.clip(dist_matrix, 0, 1) # 防止浮点误差
            
            # 3. 层次聚类
            condensed_dist = squareform(dist_matrix)
            Z = linkage(condensed_dist, method='ward')
            
            # 4. 切分聚类
            # t=MAX_CLUSTERS, criterion='maxclust' 保证最多生成 N 个簇
            cluster_labels = fcluster(Z, t=STRATEGY_CONFIG['MAX_CLUSTERS'], criterion='maxclust')
            
            # Step B: 组内合成 (Super Factors)
            super_X_train = pd.DataFrame(index=X_train.index)
            super_X_test = pd.DataFrame(index=X_test.index)
            
            cluster_mapping = {} # {cluster_id: [col_names]}
            
            for i, label in enumerate(cluster_labels):
                if label not in cluster_mapping: cluster_mapping[label] = []
                cluster_mapping[label].append(self.factor_cols[i])
            
            # 遍历每个簇，合成超因子
            for label, cols in cluster_mapping.items():
                # 组内等权合成 (Mean)
                # 预先标准化一下，防止某个因子方差过大主导均值
                # (虽然 FactorVAE 输出通常已经是 zscore 过的)
                scaler = StandardScaler()
                
                # Train
                cols_data_train = scaler.fit_transform(X_train[cols])
                super_factor_train = cols_data_train.mean(axis=1)
                super_X_train[f'S{label}'] = super_factor_train
                
                # Test
                cols_data_test = scaler.transform(X_test[cols])
                super_factor_test = cols_data_test.mean(axis=1)
                super_X_test[f'S{label}'] = super_factor_test

            # Step C: 组间合成 (Ridge Regression)
            # 使用 RidgeCV 自动选择正则化参数
            ridge = RidgeCV(alphas=[0.1, 1.0, 10.0])
            ridge.fit(super_X_train, y_train)
            
            # Step D: 预测
            y_pred = ridge.predict(super_X_test)
            
            # ================= 核心算法结束 =================
            
            # 3. 保存预测结果
            res_chunk = df_test[[cfg.DATE_COL, cfg.STOCK_COL, self.target_col]].copy()
            res_chunk['cluster_score'] = y_pred
            self.results.append(pl.from_pandas(res_chunk))
            
            # 4. 计算并记录“穿透权重” (Effective Weights)
            # 我们想知道原始每个因子的权重是多少
            # Weight(Original) = Weight(Super) * (1 / Count(Cluster))
            # 这是一个近似，假设组内是等权平均
            
            current_weights = pd.Series(0.0, index=self.factor_cols)
            
            for i, label in enumerate(cluster_labels):
                col_name = self.factor_cols[i]
                # 超因子的系数
                super_coef = ridge.coef_[list(cluster_mapping.keys()).index(label)]
                # 该簇包含的因子数量
                n_members = len(cluster_mapping[label])
                # 分摊权重
                current_weights[col_name] = super_coef / n_members
                
            weight_record = current_weights.to_dict()
            weight_record['date'] = test_start
            self.effective_weights.append(weight_record)
            
            current_date += relativedelta(months=STRATEGY_CONFIG['ROLLING_STEP_MONTHS'])
            pbar.update(1)
            
        pbar.close()
        
        if not self.results: return None, None
        return pl.concat(self.results), pd.DataFrame(self.effective_weights).set_index('date')

# ================= 3. 绩效评估 (复用) =================
def evaluate_performance(df_preds):
    print("\n>>> 3. Evaluating Performance...")
    
    # 转 Pandas
    df = df_preds.to_pandas()
    target_col = STRATEGY_CONFIG['TARGET_LABEL']
    
    # A. RankIC
    ic_series = df.groupby(cfg.DATE_COL).apply(
        lambda x: x['cluster_score'].corr(x[target_col], method='spearman')
    )
    
    print(f"    Mean RankIC: {ic_series.mean():.4f}")
    print(f"    ICIR: {ic_series.mean() / ic_series.std():.4f}")
    print(f"    Win Rate: {(ic_series > 0).mean():.2%}")
    
    # B. 分层回测 (Top - Bottom)
    df['group'] = df.groupby(cfg.DATE_COL)['cluster_score'].transform(
        lambda x: pd.qcut(x, 5, labels=False, duplicates='drop')
    )
    group_ret = df.groupby([cfg.DATE_COL, 'group'])[target_col].mean().unstack()
    ls_ret = group_ret[4] - group_ret[0]
    cum_ret = (1 + ls_ret/100).cumprod()
    
    # 绘图
    os.makedirs(STRATEGY_CONFIG['OUTPUT_DIR'], exist_ok=True)
    plt.figure(figsize=(12, 10))
    
    plt.subplot(3, 1, 1)
    ic_series.cumsum().plot()
    plt.title(f"Cumulative RankIC (Cluster Stacking - {target_col})")
    plt.grid(True)
    
    plt.subplot(3, 1, 2)
    cum_ret.plot(color='green')
    plt.title("Long-Short Portfolio Return")
    plt.grid(True)
    
    plt.subplot(3, 1, 3)
    ic_series.rolling(12).mean().plot(label='12M Rolling IC')
    plt.axhline(0, color='black', linestyle='--')
    plt.title("Rolling IC Stability")
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(STRATEGY_CONFIG['OUTPUT_DIR'], 'cluster_performance.png'))
    print(f"    Plots saved.")

def plot_weights(df_weights):
    plt.figure(figsize=(15, 10))
    
    # 归一化权重 (方便观察相对重要性)
    df_norm = df_weights.div(df_weights.abs().sum(axis=1), axis=0)
    
    sns.heatmap(df_norm.T, cmap="RdBu_r", center=0)
    plt.title("Effective Factor Weights (Implied by Cluster+Ridge)")
    plt.xlabel("Date")
    plt.ylabel("Original Factor Name")
    plt.tight_layout()
    
    plt.savefig(os.path.join(STRATEGY_CONFIG['OUTPUT_DIR'], 'cluster_weights.png'))
    print("    Weights heatmap saved.")

def print_and_save_weights(df_weights):
    """
    打印具体权重数值并保存到CSV
    """
    print("\n" + "="*60)
    print(">>> 4. Weight Statistics & Details")
    print("="*60)

    # 1. 保存全量权重历史到 CSV
    csv_path = os.path.join(STRATEGY_CONFIG['OUTPUT_DIR'], 'detailed_weights.csv')
    df_weights.to_csv(csv_path)
    print(f"    [√] Full weight history saved to: {csv_path}")
    
    # 2. 打印最新一期的权重 (Latest)
    latest_date = df_weights.index[-1]
    latest_weights = df_weights.loc[latest_date].sort_values(ascending=False)
    
    print(f"\n    [Latest Weights] Date: {latest_date.strftime('%Y-%m-%d')}")
    print("    " + "-"*50)
    print(f"    {'Factor Name':<60} | {'Weight':>10}")
    print("    " + "-"*50)
    for name, weight in latest_weights.items():
        print(f"    {name:<60} | {weight:>10.4f}")
    
    # 3. 打印全时段平均权重 (Mean)
    mean_weights = df_weights.mean().sort_values(ascending=False)
    
    print(f"\n    [Average Weights] (Mean over {len(df_weights)} periods)")
    print("    " + "-"*50)
    print(f"    {'Factor Name':<60} | {'Avg Wgt':>10}")
    print("    " + "-"*50)
    for name, weight in mean_weights.items():
        print(f"    {name:<60} | {weight:>10.4f}")
    
    print("="*60 + "\n")

# ================= 主入口 =================
def main():
    # 1. 准备数据
    df_pool, factor_cols = load_and_align_data()
    
    # 2. 运行聚类合成
    stacker = RollingClusterStacker(df_pool, factor_cols)
    df_preds, df_weights = stacker.run()
    
    if df_preds is None:
        return
    
    # 3. 评估
    evaluate_performance(df_preds)
    plot_weights(df_weights)
    
    # 4. 保存最终因子
    save_path = os.path.join(STRATEGY_CONFIG['OUTPUT_DIR'], 'cluster_factors.parquet')
    df_preds.write_parquet(save_path)
    print(f"    Final factor saved to: {save_path}")

    print_and_save_weights(df_weights)

if __name__ == "__main__":
    main()