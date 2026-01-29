import polars as pl
import os
import config as cfg


# ================= 配置 =================
CONFIG = {
    # 输入：L5 因子文件路径 (指向你合成的最终因子)
    'INPUT_FACTOR_PATH': os.path.join(cfg.L5_DIAMOND_FACTOR_DIR, '**/*.parquet'),
    
    # 输入：L1 市值数据路径
    'INPUT_MV_PATH': os.path.join(cfg.L1_BRONZE_DAILY_DIR, "**/*.parquet"),
    
    # 输出：过滤后的因子保存路径
    'OUTPUT_DIR': './factors/filtered_factors/',
    'OUTPUT_FILENAME': 'top3000_cluster_factors.parquet',
    
    # 筛选数量
    'TOP_N': 3000,

    # 筛选列
    'FACTOR_COLS': ['factorvae_20d', 'factorvae_10d', 'factorvae_20d_min3d', 'factorvae_20d_min5d', 'factorvae_10d_min3d',
                     'factorvae_10d_min5d', 'factorvae_5d', 'factorvae_1d', 'factorvae_5d_min3d', 'factorvae_1d_min3d'],
    
    # 使用的市值指标 ('circ_mv': 流通市值, 'total_mv': 总市值)
    # A股通常使用流通市值来划分指数
    'MV_COL': 'circ_mv' 
}

def main():
    print("="*60)
    print(f"开始筛选市值 Top {CONFIG['TOP_N']} 股票")
    print("="*60)
    
    # 1. Lazy Load 因子数据
    print(f"1. 加载因子数据: {CONFIG['INPUT_FACTOR_PATH']}")
    try:
        q_factor = pl.scan_parquet(CONFIG['INPUT_FACTOR_PATH']).select([
        cfg.DATE_COL, 
        cfg.STOCK_COL, 
        *CONFIG['FACTOR_COLS'],
        pl.col('dt')
    ])
    except Exception as e:
        print(f"[Error] 无法读取因子文件: {e}")
        return

    # 2. Lazy Load 市值数据
    print(f"2. 加载市值数据: {cfg.L1_BRONZE_DAILY_DIR}")
    # 只取必要的列：日期、代码、市值
    q_mv = pl.scan_parquet(CONFIG['INPUT_MV_PATH']).select([
        cfg.DATE_COL, 
        cfg.STOCK_COL, 
        CONFIG['MV_COL'],
    ])

    # 3. 关联数据
    print("3. 关联因子与市值...")
    join_keys = [cfg.DATE_COL, cfg.STOCK_COL]
    
    q_merged = q_factor.join(
        q_mv,
        on=join_keys,
        how="inner" # 交集，确保既有因子又有市值
    )

    # 4. 执行筛选 (Window Function)
    print(f"4. 执行每日排名与筛选 (Top {CONFIG['TOP_N']})...")
    
    # 逻辑：按日期分组，按市值降序排名，取 rank <= 1000
    # method='ordinal' 保证排名唯一 (1..N)
    q_filtered = q_merged.filter(
        pl.col(CONFIG['MV_COL'])
          .rank(method='ordinal', descending=True)
          .over(cfg.DATE_COL) <= CONFIG['TOP_N']
    )
    
    # 5. 清理列 (移除市值列，只保留因子和ID)
    # 如果你想保留市值列用于分析，可以注释掉下面这一行
    # q_filtered = q_filtered.drop(CONFIG['MV_COL'])

    # 6. 执行计算并保存
    os.makedirs(CONFIG['OUTPUT_DIR'], exist_ok=True)
    save_dir = CONFIG['OUTPUT_DIR']
    
    print(f"5. 正在计算并写入磁盘: {save_dir} ...")
    
    # 这里我们直接 collect 到内存再 write，如果内存不够可以用 sink_parquet
    df_result = q_filtered.collect()
    
    if df_result.height == 0:
        print("[Error] 结果为空！请检查日期范围或数据是否匹配。")
        return

    df_result.write_parquet(
        pl.PartitionByKey(
            base_path=save_dir, 
            by=['dt']
            ),
        mkdir=True
    )
    
    # 7. 打印统计信息
    print("\n" + "="*60)
    print("筛选完成 - 统计摘要")
    print("="*60)
    print(f"原始数据列: {q_factor.columns}")
    print(f"输出文件: {save_dir}")
    print(f"总行数: {df_result.height}")
    print(f"日期范围: {df_result[cfg.DATE_COL].min()} ~ {df_result[cfg.DATE_COL].max()}")
    
    # 验证每日数量
    count_check = df_result.group_by(cfg.DATE_COL).len().select(pl.col('len').mean()).item()
    print(f"平均每日股票数: {count_check:.1f} (应接近 {CONFIG['TOP_N']})")
    
    # 打印前几行预览
    print("-" * 30)
    print(df_result.head(5))

if __name__ == "__main__":
    main()