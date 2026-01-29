import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
import glob

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 原始数据路径 (预处理后大文件)
RAW_DATA_PATH = './make_dataset/ready_datasets/testset_20220101_20250831.parquet'
FACTOR_DATA_PATH = './factors/FactorVAE/FactorVAE_factors_seed30.parquet'
FACTOR_DATA_DIR = './factors/FactorVAE/'
ANALYSIS_SAVE_DIR = './factors/factor_analysis/FactorVAE/'

'''
    "combination_jobs": [
        {
            'job_name': 'Combined_1d_5d_10d',
            'combine_keys': ['return_1d', 'return_5d', 'return_10d'],
            'analyze_labels': ['return_1d', 'return_5d', 'return_10d']
        },
        {
            'job_name': 'Combined_All',
            'combine_keys': ['return_1d', 'return_5d', 'return_10d', 'return_15d', 'return_20d'],
            'analyze_labels': ['return_1d', 'return_5d', 'return_10d', 'return_15d', 'return_20d']
        }
    ],
    "combination_jobs": [
        {
            'job_name': 'Combined_seed_0_1_10_20_30_40_42_return_1d',
            'combine_keys': ['return_1d_seed0', 'return_1d_seed1', 'return_1d_seed10', 'return_1d_seed20', 'return_1d_seed30', 'return_1d_seed40', 'return_1d_seed42'],
            'analyze_labels': ['return_1d']
        },
        {
            'job_name': 'Combined_seed_0_1_10_20_30_40_42_return_5d',
            'combine_keys': ['return_5d_seed0', 'return_5d_seed1', 'return_5d_seed10', 'return_5d_seed20', 'return_5d_seed30', 'return_5d_seed40', 'return_5d_seed42'],
            'analyze_labels': ['return_5d']
        },
        {
            'job_name': 'Combined_seed_0_1_10_20_30_40_42_return_10d',
            'combine_keys': ['return_10d_seed0', 'return_10d_seed1', 'return_10d_seed10', 'return_10d_seed20', 'return_10d_seed30', 'return_10d_seed40', 'return_10d_seed42'],
            'analyze_labels': ['return_10d']
        },
        {
            'job_name': 'Combined_seed_0_1_10_20_30_40_42_return_15d',
            'combine_keys': ['return_15d_seed0', 'return_15d_seed1', 'return_15d_seed10', 'return_15d_seed20', 'return_15d_seed30', 'return_15d_seed40', 'return_15d_seed42'],
            'analyze_labels': ['return_15d']
        },
        {
            'job_name': 'Combined_seed_0_1_10_20_30_40_42_return_20d',
            'combine_keys': ['return_20d_seed0', 'return_20d_seed1', 'return_20d_seed10', 'return_20d_seed20', 'return_20d_seed30', 'return_20d_seed40', 'return_20d_seed42'],
            'analyze_labels': ['return_20d']
        }
    ]
'''
ANALYSIS_CONFIG = {
    # 是否运行默认的独立因子分析 (每个因子 vs 其对应的标签)
    "run_individual_analysis": False,
    
    # 是否计算相关系数矩阵
    "factor_correlation_config": {
        "run": True, # 总开关
        # (新逻辑) 定义要分析的“组” (列表的列表)
        # 每组（一个内部列表）会生成一个相关性矩阵
        "groups": [
            ['return_1d'],
            ['return_5d'],
            ['return_10d'],
            ['return_15d'],
            ['return_20d'],
            # 示例 1: 只分析所有 '1d' 和 '5d' 因子之间的相关性
            ["return_1d", "return_5d"],
            
            # 示例 3: (可选) 假设您有不同种子的因子
            # ["seed10", "seed42"], 
            
            # 示例 4: 分析所有因子 (使用特殊关键字 'all')
            # ["all"] 
        ]
    },
    # (可选) 定义要运行的因子组合任务列表
    # job_name: 用于文件名和报告
    # combine_keys: 用于从 factors_df 筛选的关键字 (等权组合)
    # analyze_labels: 组合出的因子要对比的标签

    
}


def load_market_data(path, return_labels):
    """
    加载原始市场数据并仅保留标签列。
    """
    df = pd.read_parquet(path)
    df['trade_date'] = pd.to_datetime(df['trade_date'])
    df = df.set_index(['trade_date', 'stock_code'])
    
    label_names = return_labels

    # 检查列是否存在
    missing_cols = [col for col in return_labels if col not in df.columns]
    if missing_cols:
        print(f"警告: 原始数据中缺少以下标签列: {missing_cols}")
        label_names = [col for col in label_names if col in df.columns]
        
    df = df[label_names]
    return df

def calculate_ic_series(merged_df, factor_col, return_col, method='spearman'):
    """
    按天分组计算 IC (Pearson 或 Spearman)。
    """
    print(f"Calculating daily {method} IC for {factor_col} vs {return_col}...")
    
    # 关键：在分组前丢弃无效数据
    # 这会正确处理不同标签长度（如 return_20d）导致的 NaN
    clean_df = merged_df[[factor_col, return_col]].dropna()

    # 核心：groupby('datetime')
    daily_ic = clean_df.groupby('trade_date').apply(
        lambda x: x[factor_col].corr(x[return_col], method=method)
    )
    
    daily_ic.name = f"IC_{method}"
    return daily_ic

def analyze_ic_series(ic_series, factor_name, method):
    """
    对 IC 时间序列进行标准分析。
    """
    mean_ic = ic_series.mean()
    std_ic = ic_series.std()
    # 避免除以0
    icir = mean_ic / (std_ic + 1e-9)
    
    t_stat = (mean_ic / (std_ic / np.sqrt(len(ic_series) + 1e-9) + 1e-9))
    positive_ratio = (ic_series > 0).mean()
    
    print(f"\n--- IC 统计分析 ({factor_name} - {method}) ---")
    print(f"Mean IC (IC均值):              {mean_ic:.4f}")
    print(f"Std Dev IC (IC标准差):         {std_ic:.4f}")
    print(f"ICIR (信息比率):             {icir:.4f}")
    print(f"T-statistic (T值):           {t_stat:.2f}")
    print(f"Positive IC Ratio (IC>0 比例): {positive_ratio:.4f}")
    print("--------------------------------" + "-" * (len(factor_name) + len(method)))
    
    return {"Mean_IC": mean_ic, "ICIR": icir}

def plot_monthly_ic_heatmap(result, ic_series, factor_name, y_col, method, save_dir):
    """
    (新增功能) 绘制月度 IC 均值热力图。
    """
    monthly_ic = ic_series.resample('M').mean()
    monthly_ic_pivot = monthly_ic.to_frame()
    monthly_ic_pivot['Year'] = monthly_ic_pivot.index.year
    monthly_ic_pivot['Month'] = monthly_ic_pivot.index.month
    
    try:
        pivot_table = monthly_ic_pivot.pivot_table(
            index='Year', 
            columns='Month', 
            values=ic_series.name
        )
    except Exception as e:
        print(f"创建热力图失败: {e}")
        return

    plt.figure(figsize=(12, 8))
    sns.heatmap(
        pivot_table, 
        annot=True, 
        fmt=".2f", 
        cmap="vlag", # 使用红-白-蓝 (vlag) 色彩映射
        center=0,   # 中心设为 0
        linewidths=.5
    )
    plt.title(f'月度 IC 均值热力图 (Monthly IC Heatmap)\n{factor_name} ({method})\nIC均值：{result["Mean_IC"]}  ICIR：{result["ICIR"]}')
    plt.xlabel('Month')
    plt.ylabel('Year')
    
    save_path = os.path.join(save_dir, f"Heatmap_{factor_name}_{y_col}_{method}.png")
    plt.savefig(save_path)
    print(f"月度热力图已保存到: {save_path}")
    plt.close()

def analyze_factor_correlation(factors_df, save_dir, keyword_list, job_name):
    """
    (新增功能) 计算并绘制因子间的相关性矩阵。
    """
    print(f"\n*** 运行因子相关性分析 (任务: {job_name}) ***")
    
    if "all" in keyword_list:
        selected_cols = factors_df.columns.tolist()
        title_key = "All_Factors"
    else:
        # (新逻辑) 筛选出包含 *任何* 关键字的列
        selected_cols = []
        for factor_col in factors_df.columns:
            for key in keyword_list:
                if key in factor_col:
                    selected_cols.append(factor_col)
                    break # 避免重复添加
        selected_cols = sorted(list(set(selected_cols)))
        title_key = job_name

    if len(selected_cols) <= 1:
        print(f"跳过: 仅找到 1 个或 0 个因子 (关键字: {keyword_list})。无法计算矩阵。")
        return

    print(f"找到 {len(selected_cols)} 个因子进行比较。")
    
    # 提取子 DataFrame
    group_df = factors_df[selected_cols]
    
    # 使用 Spearman (Rank) 相关性
    corr_matrix = group_df.corr(method='spearman')
    
    print(f"因子相关性矩阵 ({title_key} - Spearman):")
    print(corr_matrix.to_string(float_format="%.2f")) # 打印完整矩阵
    
    # 动态调整热力图大小
    fig_size_w = max(10, len(corr_matrix.columns) * 1)
    fig_size_h = max(8, len(corr_matrix.columns) * 0.8)
    
    plt.figure(figsize=(fig_size_w, fig_size_h))
    sns.heatmap(
        corr_matrix, 
        annot=True, 
        fmt=".2f", 
        cmap="vlag", 
        center=0,
        linewidths=.5,
        annot_kws={"size": 10} # 调整字体大小
    )
    plt.title(f'因子相关性矩阵 (Factor Correlation - {title_key})')
    
    save_path = os.path.join(save_dir, f"Factor_Correlation_Matrix_{title_key}.png")
    plt.savefig(save_path, bbox_inches='tight') # bbox_inches='tight' 确保标签不被截断
    print(f"因子相关性热力图已保存到: {save_path}")
    plt.close()

def run_individual_factor_analysis(factors_df, merged_df, return_labels):
    """
    执行原有的独立因子分析。
    """
    print("\n*** 运行独立因子分析 ***")

    # 逐个分析因子
    factor_cols = factors_df.columns.tolist()
    
    for factor_col in factor_cols:
        # 匹配因子和标签 (例如 'FactorVAE_return_1d' 匹配 'return_1d')
        return_col = None
        for label in return_labels:
            if label in factor_col:
                return_col = label
                break
        
        if return_col is None:
            print(f"\n跳过: 找不到 {factor_col} 对应的收益率标签。")
            continue
            
        if return_col not in merged_df.columns:
            print(f"\n跳过: 收益率标签 {return_col} 不在合并后的 DataFrame 中。")
            continue

        print(f"\n=======================================================")
        print(f"======= 正在分析因子: {factor_col} vs {return_col} =======")
        print(f"=======================================================")

        # --- 计算普通 IC (Pearson) ---
        ic_pearson = calculate_ic_series(merged_df, factor_col, return_col, method='pearson')
        analyze_ic_series(ic_pearson, factor_col, 'Pearson')

        # --- 计算 Rank IC (Spearman) ---
        ic_spearman = calculate_ic_series(merged_df, factor_col, return_col, method='spearman')
        res = analyze_ic_series(ic_spearman, factor_col, 'Spearman')
        
        # --- (新增) 绘制月度 IC 热力图 (通常使用 Rank IC) ---
        plot_monthly_ic_heatmap(res, ic_spearman, factor_col, return_col, 'Spearman', ANALYSIS_SAVE_DIR)

def run_combined_factor_analysis(job_config, factors_df, merged_df, return_labels):
    """
    执行因子组合分析。
    """
    job_name = job_config['job_name']
    combine_keys = job_config['combine_keys']
    analyze_labels = job_config['analyze_labels']

    print(f"\n*** 运行因子组合分析: {job_name} ***")
    
    # 1. 检查 analyze_labels 是否已提供
    if not analyze_labels:
        print(f"错误: 任务 {job_name} 缺少 'analyze_labels'。")
        return
        
    # 2. 根据 combine_keys 筛选因子列
    selected_cols = []
    for factor_col in factors_df.columns:
        for key in combine_keys:
            if key in factor_col:
                selected_cols.append(factor_col)
                break # 避免重复添加
    
    selected_cols = sorted(list(set(selected_cols))) # 确保唯一性并排序
    
    if not selected_cols:
        print(f"警告: 任务 {job_name} 未找到任何包含 {combine_keys} 的列。")
        return

    print(f"--- 正在组合 {len(selected_cols)} 个因子: {selected_cols} ---")

    # 3. 创建等权组合因子
    combined_factor_series = factors_df[selected_cols].mean(axis=1)
    
    # 4. 将新因子添加到 merged_df
    #    因为 merged_df 是 factors_df 的 'left' join 结果，索引是匹配的。
    merged_df[job_name] = combined_factor_series
    
    # 5. 遍历 analyze_labels 指定的标签进行分析
    for return_col in analyze_labels:
        if return_col not in return_labels:
            print(f"\n跳过: 标签 {return_col} 不在原始数据中。")
            continue
            
        if return_col not in merged_df.columns:
            print(f"\n跳过: 收益率标签 {return_col} 不在合并后的 DataFrame 中。")
            continue

        print(f"\n=======================================================")
        print(f"======= 正在分析因子: {job_name} vs {return_col} =======")
        print(f"=======================================================")

        # --- 计算普通 IC (Pearson) ---
        ic_pearson = calculate_ic_series(merged_df, job_name, return_col, method='pearson')
        analyze_ic_series(ic_pearson, job_name, 'Pearson')

        # --- 计算 Rank IC (Spearman) ---
        ic_spearman = calculate_ic_series(merged_df, job_name, return_col, method='spearman')
        res = analyze_ic_series(ic_spearman, job_name, 'Spearman')
        
        # --- (新增) 绘制月度 IC 热力图 (通常使用 Rank IC) ---
        plot_monthly_ic_heatmap(res, ic_spearman, job_name, return_col, 'Spearman', ANALYSIS_SAVE_DIR)

def main(args):
    # 0. 创建分析目录
    if not os.path.exists(ANALYSIS_SAVE_DIR):
        os.makedirs(ANALYSIS_SAVE_DIR)
        
    # 1. 加载因子数据
    if not os.path.exists(FACTOR_DATA_DIR):
        print(f"错误：因子目录 {FACTOR_DATA_DIR} 不存在。")
        return
    
    # 查找目录中的所有 parquet 文件
    factor_files = glob.glob(os.path.join(FACTOR_DATA_DIR, "*.parquet"))
    
    if not factor_files:
        print(f"错误：在 {FACTOR_DATA_DIR} 中未找到任何 .parquet 因子文件。")
        return
        
    print(f"找到 {len(factor_files)} 个因子文件，正在加载和合并...")

    all_dfs_indexed = []
    for f_path in factor_files:
        try:
            # 1. 读取文件
            df = pd.read_parquet(f_path)
            
            # 2. 转换日期并立即设置索引
            df['trade_date'] = pd.to_datetime(df['trade_date'])
            df = df.set_index(['trade_date', 'stock_code'])
            
            # 3. 添加到列表
            all_dfs_indexed.append(df)
        except Exception as e:
            print(f"警告: 读取或处理文件 {f_path} 失败: {e}")
    
    if not all_dfs_indexed:
        print("错误：所有 parquet 文件都读取失败。")
        return
        
    # 4. 按列合并 (axis=1)，将所有文件合并为一个宽表
    factors_df = pd.concat(all_dfs_indexed, axis=1)
    
    # (可选) 处理因重复运行而可能出现的重复列
    factors_df = factors_df.loc[:, ~factors_df.columns.duplicated(keep='first')]

    print(f"成功加载并合并所有因子数据，形状: {factors_df.shape}")

    '''# --- 运行因子相关性分析 ---'''
    corr_config = ANALYSIS_CONFIG.get("factor_correlation_config", {})
    if corr_config.get("run", False):
        # group_lists 是一个 "列表的列表"
        group_lists = corr_config.get("groups", [])
        if not group_lists:
            print("警告: 'factor_correlation_config' 已启用, 但未指定 'groups'。")
        
        for i, keyword_list in enumerate(group_lists):
            if not isinstance(keyword_list, list):
                print(f"跳过: 'groups' 中的配置项必须是列表 (list)，但收到了: {keyword_list}")
                continue
            
            # 创建一个任务名称
            job_name = f"{'_'.join(keyword_list)}"
            if "all" in keyword_list:
                job_name = "CorrGroup_All_Factors"
                
            # 调用新函数
            analyze_factor_correlation(factors_df, ANALYSIS_SAVE_DIR, keyword_list, job_name)

    # 2. 加载行情数据 (标签)
    # 假设原始数据中的列名与 'label_map' 一致

    return_labels = ['return_1d', 'return_5d', 'return_10d', 'return_15d', 'return_20d']

    market_df = load_market_data(RAW_DATA_PATH, return_labels)
    print(f"成功加载行情数据，形状: {market_df.shape}")

    # 3. (最佳实践) 合并数据
    merged_df = factors_df.join(market_df, how='left')

    print(f"合并后数据形状: {merged_df.shape}")

    # 4. 根据配置运行分析
    # 运行独立因子分析
    if ANALYSIS_CONFIG.get("run_individual_analysis", False):
        run_individual_factor_analysis(factors_df, merged_df.copy(), return_labels)
        # .copy() 确保组合分析不会影响独立分析（如果未来有更复杂的操作）
    
    # 运行因子组合分析
    combination_jobs = ANALYSIS_CONFIG.get("combination_jobs", [])
    print(combination_jobs)
    if combination_jobs:
        for job_config in combination_jobs:
            if not isinstance(job_config, dict) or 'job_name' not in job_config:
                print(f"跳过无效的组合任务配置: {job_config}")
                continue
            run_combined_factor_analysis(job_config, factors_df, merged_df.copy(), return_labels)
    
    if not ANALYSIS_CONFIG.get("run_individual_analysis", False) and not combination_jobs:
        print("未配置任何分析任务。请检查 ANALYSIS_CONFIG 字典。")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Run Factor Analysis (IC, Heatmaps)')
    # 这个脚本目前不需要参数，因为它依赖于固定的路径
    # 您可以根据需要添加 --factor_path, --market_path 等
    args = parser.parse_args()
    main(args)