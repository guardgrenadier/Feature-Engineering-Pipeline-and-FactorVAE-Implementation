import polars as pl
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# === 配置引用 ===
import config as cfg

# ================= 配置部分 =================
CHECK_CONFIG = {
    # 因子文件路径 (指向你合成的 cluster_factors.parquet)
    'FACTOR_PATH': os.path.join(cfg.L5_DIAMOND_FACTOR_DIR, '**/*.parquet'),
    
    # 你的因子列名
    'FACTOR_COL': 'factorvae_1d',
    
    # 收益标签 (需与因子预测周期一致)
    'LABEL_COL': 'return_1d',
    
    # 时间范围 (建议与回测一致)
    'START_DATE': '2022-03-01',
    'END_DATE': '2025-11-30',
    
    # 结果保存路径
    'OUTPUT_DIR': './factors/style_check_report/'
}

def load_and_merge_data():
    print(">>> 1. Loading and Merging Data...")
    
    # 1. 加载 L5 因子数据
    print(f"    Scanning Factor: {CHECK_CONFIG['FACTOR_PATH']}")
    try:
        q_factor = pl.scan_parquet(CHECK_CONFIG['FACTOR_PATH'])
    except Exception as e:
        print(f"Error loading factor: {e}")
        return None

    # 2. 加载 L3 标签数据
    print(f"    Scanning Label: {cfg.L3_GOLD_STOCK_LABEL_DIR}")
    q_label = pl.scan_parquet(os.path.join(cfg.L3_GOLD_STOCK_LABEL_DIR, "**/*.parquet"))
    
    # 3. 加载 L1 流通市值数据 (用于划分股票池)
    # 注意：L1 数据通常很大，我们只取需要的列
    print(f"    Scanning Market Cap: {cfg.L1_BRONZE_DAILY_DIR}")
    q_mv = pl.scan_parquet(os.path.join(cfg.L1_BRONZE_DAILY_DIR, "**/*.parquet"))
    
    # 准备合并的列
    join_keys = [cfg.DATE_COL, cfg.STOCK_COL]
    
    # 4. 级联 Join
    # Factor (Base) <- Label <- MarketCap
    q_merged = q_factor.select(join_keys + [CHECK_CONFIG['FACTOR_COL']]) \
        .join(
            q_label.select(join_keys + [CHECK_CONFIG['LABEL_COL']]),
            on=join_keys,
            how="inner"
        ).join(
            q_mv.select(join_keys + ['circ_mv']),
            on=join_keys,
            how="inner"
        )
    
    # 5. 时间过滤
    start_date = datetime.strptime(CHECK_CONFIG['START_DATE'], '%Y-%m-%d').date()
    end_date = datetime.strptime(CHECK_CONFIG['END_DATE'], '%Y-%m-%d').date()
    
    q_merged = q_merged.filter(
        (pl.col(cfg.DATE_COL) >= start_date) & 
        (pl.col(cfg.DATE_COL) <= end_date)
    )
    
    # 6. 收集数据
    print("    Collecting data (this may take a moment)...")
    df = q_merged.collect().to_pandas()
    
    # 转换日期并清洗
    df[cfg.DATE_COL] = pd.to_datetime(df[cfg.DATE_COL])
    df = df.dropna()
    df = df.sort_values(cfg.DATE_COL)
    
    print(f"    Loaded {len(df)} rows.")
    return df

def assign_universes(df):
    print(">>> 2. Assigning Stock Universes (CSI 300/500/1000)...")
    
    # 每日按流通市值降序排列
    # rank=1 是市值最大的
    df['mv_rank'] = df.groupby(cfg.DATE_COL)['circ_mv'].rank(ascending=False, method='first')
    
    # 定义划分函数
    def get_universe(rank):
        if rank <= 300:
            return '1. CSI300 (Large)'
        elif rank <= 800:
            return '2. CSI500 (Mid)'
        elif rank <= 1800:
            return '3. CSI1000 (Small)'
        else:
            return '4. Micro Cap (Tiny)'
            
    # 应用划分
    # 使用 numpy.select 或者 map 可能会更快，这里为了清晰用 apply
    # 优化速度：利用 pandas cut
    conditions = [
        (df['mv_rank'] <= 300),
        (df['mv_rank'] > 300) & (df['mv_rank'] <= 800),
        (df['mv_rank'] > 800) & (df['mv_rank'] <= 1800),
        (df['mv_rank'] > 1800)
    ]
    choices = ['1. CSI300', '2. CSI500', '3. CSI1000', '4. Micro']
    
    df['universe'] = np.select(conditions, choices, default='Unknown')
    
    # 打印一下各组样本数分布，检查是否合理
    dist = df['universe'].value_counts().sort_index()
    print("    Sample distribution:")
    print(dist)
    
    return df

def analyze_style_performance(df):
    print(">>> 3. Analyzing IC by Universe...")
    os.makedirs(CHECK_CONFIG['OUTPUT_DIR'], exist_ok=True)
    
    factor_col = CHECK_CONFIG['FACTOR_COL']
    label_col = CHECK_CONFIG['LABEL_COL']
    
    # 1. 分组计算每日 IC
    # GroupBy: [Date, Universe]
    print("    Calculating daily IC per universe...")
    
    daily_ic = df.groupby([cfg.DATE_COL, 'universe']).apply(
        lambda x: x[factor_col].corr(x[label_col], method='spearman')
    ).reset_index()
    daily_ic.columns = ['date', 'universe', 'ic']
    
    # 2. 统计汇总
    summary = daily_ic.groupby('universe')['ic'].agg(['mean', 'std', 'count'])
    summary['icir'] = summary['mean'] / summary['std']
    summary['win_rate'] = daily_ic[daily_ic['ic'] > 0].groupby('universe')['ic'].count() / summary['count']
    
    print("\n" + "="*60)
    print(" 分域因子表现 (Rank IC Performance by Universe)")
    print("="*60)
    print(summary[['mean', 'icir', 'win_rate']].round(4))
    print("="*60 + "\n")
    
    # 保存 CSV
    summary.to_csv(os.path.join(CHECK_CONFIG['OUTPUT_DIR'], 'universe_ic_summary.csv'))
    
    return daily_ic, summary

def plot_results(daily_ic, summary):
    print(">>> 4. Plotting Results...")
    
    # 设置绘图风格
    sns.set_theme(style="whitegrid")
    
    # 图 1: 各指数平均 IC 柱状图
    plt.figure(figsize=(10, 6))
    ax = sns.barplot(x=summary.index, y=summary['mean'], palette="viridis")
    plt.title(f"Mean RankIC by Universe ({CHECK_CONFIG['LABEL_COL']})")
    plt.ylabel("Mean RankIC")
    plt.xlabel("Universe")
    # 添加数值标签
    for i in ax.containers:
        ax.bar_label(i, fmt='%.3f')
    
    plt.savefig(os.path.join(CHECK_CONFIG['OUTPUT_DIR'], '1_ic_bar_chart.png'))
    plt.close()
    
    # 图 2: 累积 IC 曲线对比
    # 需要 Pivot 数据: index=date, columns=universe, values=ic
    ic_pivot = daily_ic.pivot(index='date', columns='universe', values='ic').fillna(0)
    ic_cumsum = ic_pivot.cumsum()
    
    plt.figure(figsize=(12, 8))
    for col in ic_cumsum.columns:
        plt.plot(ic_cumsum.index, ic_cumsum[col], label=col, linewidth=2)
        
    plt.title("Cumulative IC by Universe")
    plt.legend()
    plt.ylabel("Cumulative RankIC")
    plt.grid(True, linestyle='--', alpha=0.5)
    
    plt.savefig(os.path.join(CHECK_CONFIG['OUTPUT_DIR'], '2_cumulative_ic_curves.png'))
    plt.close()
    
    print(f">>> Charts saved to {CHECK_CONFIG['OUTPUT_DIR']}")

def main():
    # 1. 加载数据
    df = load_and_merge_data()
    if df is None: return
    
    # 2. 划分股票池
    df = assign_universes(df)
    
    # 3. 计算统计量
    daily_ic, summary = analyze_style_performance(df)
    
    # 4. 绘图
    plot_results(daily_ic, summary)

if __name__ == "__main__":
    main()