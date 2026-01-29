import polars as pl
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr
#import empyrical  # 可选，如果没有安装，脚本里我也手写了计算逻辑
from tqdm.auto import tqdm
import warnings

# === 配置引用 ===
import config as cfg

# 屏蔽 Matplotlib 警告
warnings.filterwarnings("ignore")
plt.style.use('ggplot')

# ================= 配置部分 =================
BACKTEST_CONFIG = {
    # 因子文件路径 (指向你刚才生成的合成因子文件)
    'FACTOR_PATH': os.path.join(cfg.L5_DIAMOND_FACTOR_DIR, '**/*.parquet'),
    
    # 因子列名 (你合成的因子叫什么名字？)
    # 如果是 cluster_stacking.py 生成的，通常叫 'cluster_score' 或 'stacked_score'
    'FACTOR_COL': 'factorvae_1d',
    
    # 对标的收益率标签 (必须与因子的预测周期一致)
    'LABEL_COL': 'return_1d',
    'CALC_RET_COL': 'return_5d', 
    # 回测时间段
    'START_DATE': '2022-03-01',
    'END_DATE': '2025-11-30',
    
    # 分层数量 (Group 1 ~ Group N)
    'N_QUANTILES': 5,
    
    # 资金分配 (默认多头组等权)
    'WEIGHTING': 'equal', 
    
    # 结果输出
    'OUTPUT_DIR': './factors/backtest_report/'
}

class FactorBacktester:
    def __init__(self, config):
        self.cfg = config
        os.makedirs(self.cfg['OUTPUT_DIR'], exist_ok=True)
        
    def load_data(self):
        print(">>> 1. Loading Data...")
        
        # 1. 读取因子数据
        # 假设因子文件里有 [date, stock, factor_value]
        print(f"    Reading Factor: {self.cfg['FACTOR_PATH']}")
        q_factor = pl.read_parquet(self.cfg['FACTOR_PATH']).lazy()
        
        # 2. 读取标签数据
        print(f"    Reading Label: {cfg.L3_GOLD_STOCK_LABEL_DIR}")
        q_label = pl.scan_parquet(os.path.join(cfg.L3_GOLD_STOCK_LABEL_DIR, "**/*.parquet"))
        
        # 3. 合并
        join_keys = [cfg.DATE_COL, cfg.STOCK_COL]
        target_label = self.cfg['LABEL_COL']
        calc_ret_col = self.cfg['CALC_RET_COL']
        
        q_merged = q_factor.join(
            q_label.select(join_keys + [target_label, calc_ret_col]),
            on=join_keys,
            how="inner"
        )
        
        # 4. 过滤时间与清洗
        start_date = pd.Timestamp(self.cfg['START_DATE']).date()
        end_date = pd.Timestamp(self.cfg['END_DATE']).date()
        
        q_merged = q_merged.filter(
            (pl.col(cfg.DATE_COL) >= start_date) & 
            (pl.col(cfg.DATE_COL) <= end_date)
        )
        
        df = q_merged.collect().to_pandas()
        
        # 转换类型
        df[cfg.DATE_COL] = pd.to_datetime(df[cfg.DATE_COL])
        df = df.dropna(subset=[self.cfg['FACTOR_COL'], target_label])
        df = df.sort_values(cfg.DATE_COL)
        
        self.df = df
        print(f"    Loaded {len(df)} rows.")

    def analyze_ic(self):
        print(">>> 2. Calculating IC Metrics...")
        factor_col = self.cfg['FACTOR_COL']
        label_col = self.cfg['LABEL_COL']
        
        # 计算每日 RankIC
        # 使用 groupby apply 比较慢，但在数据量不大时可接受
        self.ic_series = self.df.groupby(cfg.DATE_COL).apply(
            lambda x: x[factor_col].corr(x[label_col], method='spearman')
        )
        
        # 统计指标
        ic_mean = self.ic_series.mean()
        ic_std = self.ic_series.std()
        icir = ic_mean / ic_std if ic_std != 0 else 0
        win_rate = (self.ic_series > 0).mean()
        t_stat = ic_mean / (ic_std / np.sqrt(len(self.ic_series)))
        
        print(f"    RankIC Mean: {ic_mean:.4f}")
        print(f"    ICIR:        {icir:.4f}")
        print(f"    Win Rate:    {win_rate:.2%}")
        print(f"    t-stat:      {t_stat:.2f}")
        
        self.metrics = {
            'RankIC': ic_mean, 'ICIR': icir, 'WinRate': win_rate
        }

    def analyze_layers(self):
        print(">>> 3. Calculating Layered Returns (Quantiles)...")
        factor_col = self.cfg['FACTOR_COL']
        calc_col = self.cfg['CALC_RET_COL'] # 使用日收益
        n_q = self.cfg['N_QUANTILES']
        
        # 每日分组
        # group=0 是因子值最小的组，group=N-1 是因子值最大的组
        self.df['group'] = self.df.groupby(cfg.DATE_COL)[factor_col].transform(
            lambda x: pd.qcut(x, n_q, labels=False, duplicates='drop')
        )
        
        # 计算每组的日均收益
        # 注意：这里的 label 通常是百分比 (如 5.0 代表 5%)
        # 如果是小数 (0.05)，下面计算净值时要去掉 /100
        self.group_ret = self.df.groupby([cfg.DATE_COL, 'group'])[calc_col].mean().unstack()
        
        # 计算多空收益 (Top - Bottom)
        self.long_ret = self.group_ret[n_q - 1]
        self.short_ret = self.group_ret[0]
        self.ls_ret = self.long_ret - self.short_ret
        
        # 计算净值曲线 (假设 label 是百分比)
        self.group_nav = (1 + self.group_ret / 100).cumprod()
        self.ls_nav = (1 + self.ls_ret / 100).cumprod()
        
        # 计算最大回撤 (Long-Short)
        running_max = self.ls_nav.cummax()
        drawdown = (self.ls_nav - running_max) / running_max
        max_dd = drawdown.min()
        
        # 计算年化收益
        total_ret = self.ls_nav.iloc[-1] - 1
        days = (self.ls_nav.index[-1] - self.ls_nav.index[0]).days
        ann_ret = (1 + total_ret) ** (365/days) - 1
        
        print(f"    L/S Ann Return: {ann_ret:.2%}")
        print(f"    Max Drawdown:   {max_dd:.2%}")

    def analyze_turnover(self):
        print(">>> 4. Calculating Signal Turnover...")
        # 计算 Top 组的换手率
        # 定义：今天 Top 组的股票，有多少昨天不在 Top 组
        
        n_q = self.cfg['N_QUANTILES']
        top_group = n_q - 1
        
        # 筛选出 Top 组的股票
        top_stocks = self.df[self.df['group'] == top_group].copy()
        
        # 按日期聚合股票列表
        daily_stocks = top_stocks.groupby(cfg.DATE_COL)[cfg.STOCK_COL].apply(set)
        
        turnover_list = []
        dates = daily_stocks.index
        
        for i in range(1, len(dates)):
            curr_stocks = daily_stocks.iloc[i]
            prev_stocks = daily_stocks.iloc[i-1]
            
            # 换手率 = 1 - (交集数量 / 今天持仓数量)
            # 这代表了今天新买入的比例
            intersect = len(curr_stocks.intersection(prev_stocks))
            if len(curr_stocks) > 0:
                turnover = 1 - intersect / len(curr_stocks)
            else:
                turnover = 0
            turnover_list.append(turnover)
            
        self.turnover_series = pd.Series(turnover_list, index=dates[1:])
        avg_turnover = self.turnover_series.mean()
        print(f"    Avg Daily Turnover (Top Group): {avg_turnover:.2%}")

    def plot_results(self):
        print(">>> 5. Plotting Results...")
        save_dir = self.cfg['OUTPUT_DIR']
        
        # 图1: 分层净值曲线
        plt.figure(figsize=(12, 6))
        for col in self.group_nav.columns:
            label = f'Group {col+1}' + (' (Short)' if col==0 else '') + (' (Long)' if col==self.cfg['N_QUANTILES']-1 else '')
            plt.plot(self.group_nav.index, self.group_nav[col], label=label, linewidth=2 if col in [0, self.cfg['N_QUANTILES']-1] else 1)
        plt.title(f"Layered Backtest ({self.cfg['N_QUANTILES']} Quantiles)")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(save_dir, '1_layered_nav.png'))
        plt.close()
        
        # 图2: 多空收益与回撤
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), gridspec_kw={'height_ratios': [2, 1]}, sharex=True)
        ax1.plot(self.ls_nav.index, self.ls_nav, color='red', label='Long-Short NAV')
        ax1.set_title("Long-Short Strategy Performance")
        ax1.legend()
        ax1.grid(True)
        
        dd = (self.ls_nav - self.ls_nav.cummax()) / self.ls_nav.cummax()
        ax2.fill_between(dd.index, dd, 0, color='gray', alpha=0.3, label='Drawdown')
        ax2.set_title("Drawdown")
        ax2.legend()
        ax2.grid(True)
        plt.savefig(os.path.join(save_dir, '2_ls_performance.png'))
        plt.close()
        
        # 图3: IC 叠加图 (累积IC曲线 + 每日IC柱状图)
        fig, ax1 = plt.subplots(figsize=(12, 6))
        
        # 柱状图 (每日IC)
        # 用不同颜色区分正负
        colors = ['red' if v > 0 else 'green' for v in self.ic_series]
        ax1.bar(self.ic_series.index, self.ic_series, color=colors, alpha=0.3, label='Daily IC', width=2)
        ax1.set_ylabel('Daily IC')
        ax1.set_ylim(-0.5, 0.5) # 限制一下范围以免柱子太高遮挡曲线
        
        # 折线图 (累积IC)
        ax2 = ax1.twinx()
        cum_ic = self.ic_series.cumsum()
        ax2.plot(cum_ic.index, cum_ic, color='blue', linewidth=2, label='Cumulative IC')
        ax2.set_ylabel('Cumulative IC')
        
        plt.title("IC Analysis: Cumulative & Daily")
        lines, labels = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax2.legend(lines + lines2, labels + labels2, loc='upper left')
        plt.savefig(os.path.join(save_dir, '3_ic_analysis.png'))
        plt.close()
        
        # 图4: 月度 IC 热力图
        # 创建月度透视表
        ic_monthly = self.ic_series.resample('M').mean()
        ic_df = pd.DataFrame({'IC': ic_monthly})
        ic_df['Year'] = ic_df.index.year
        ic_df['Month'] = ic_df.index.month
        
        pivot_table = ic_df.pivot(index='Year', columns='Month', values='IC')
        
        plt.figure(figsize=(10, 6))
        sns.heatmap(pivot_table, annot=True, fmt=".3f", cmap="RdBu_r", center=0)
        plt.title("Monthly Mean IC Heatmap")
        plt.savefig(os.path.join(save_dir, '4_monthly_ic_heatmap.png'))
        plt.close()
        
        print(f">>> All plots saved to {save_dir}")

    def run(self):
        self.load_data()
        self.analyze_ic()
        self.analyze_layers()
        self.analyze_turnover()
        self.plot_results()

if __name__ == "__main__":
    # 你可以在这里修改配置，或者让它自动读取配置文件
    # 确保 PATH 指向的是你 cluster_stacking.py 生成的文件
    backtester = FactorBacktester(BACKTEST_CONFIG)
    backtester.run()