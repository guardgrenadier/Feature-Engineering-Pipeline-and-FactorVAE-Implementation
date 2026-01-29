import polars as pl
import config as cfg
import os
import time

def check_data_integrity(data_path, start_date=None, end_date=None):
    """
    检查数据完整性
    :param data_path: Parquet 数据目录
    :param start_date: 起始日期 (字符串 'YYYY-MM-DD' 或 None)
    :param end_date: 结束日期 (字符串 'YYYY-MM-DD' 或 None)
    """
    start_time = time.time()
    
    print("="*60)
    print(f"开始检查数据完整性")
    print(f"数据路径: {data_path}")
    if start_date or end_date:
        print(f"筛选范围: {start_date if start_date else 'Start'} 至 {end_date if end_date else 'End'}")
    else:
        print(f"筛选范围: 全量数据")
    print("="*60)

    # 1. 扫描数据 (Lazy模式)
    try:
        # 递归扫描所有parquet文件
        lf = pl.scan_parquet(os.path.join(data_path, "**/*.parquet"))
    except Exception as e:
        print(f"错误: 无法读取数据文件。请检查路径是否正确。\n{e}")
        return

    # === 新增功能: 日期筛选 ===
    # 注意: 假设数据中的日期列名为 'dt'
    if start_date:
        lf = lf.filter(pl.col('dt') >= pl.lit(start_date).str.to_date())
    if end_date:
        lf = lf.filter(pl.col('dt') <= pl.lit(end_date).str.to_date())

    # 2. 获取基础元数据 (Schema & Count)
    # schema需要在collect之前获取，但filter不影响schema结构
    schema = lf.collect_schema()
    
    try:
        # 计算筛选后的总行数
        total_rows = lf.select(pl.len()).collect().item()
    except Exception as e:
        print(f"无法读取数据 (可能是路径错误或筛选后无数据): {e}")
        return

    if total_rows == 0:
        print("警告: 当前筛选条件下数据集为空！")
        return

    print(f"总行数: {total_rows:,}")
    print(f"总列数: {len(schema)}")
    
    # 3. 检查实际的日期覆盖范围和股票数量
    print("-" * 30)
    print("正在计算实际日期范围和标的覆盖...")
    meta_stats = lf.select([
        pl.col('dt').min().alias('start_date'),
        pl.col('dt').max().alias('end_date'),
        pl.col('dt').n_unique().alias('trade_days_count'),
        pl.col(cfg.STOCK_COL).n_unique().alias('stock_count')
    ]).collect()
    
    print(f"实际覆盖: {meta_stats['start_date'][0]} 至 {meta_stats['end_date'][0]}")
    print(f"交易天数: {meta_stats['trade_days_count'][0]}")
    print(f"股票数量: {meta_stats['stock_count'][0]}")

    # 4. 构建列级统计计算图
    print("-" * 30)
    print("正在计算每列的详细统计指标 (Null, NaN, Inf, Mean, Var, Quantiles)...")
    
    # 区分数值列和非数值列
    numeric_cols = [name for name, dtype in schema.items() if dtype in (pl.Float32, pl.Float64, pl.Int32, pl.Int64)]
    other_cols = [name for name in schema.keys() if name not in numeric_cols]
    
    expressions = []
    
    for col in numeric_cols:
        expressions.extend([
            pl.col(col).null_count().alias(f"{col}_null_cnt"),
            # 只有浮点数才有 NaN 和 Inf
            (pl.col(col).is_nan().sum().alias(f"{col}_nan_cnt") if schema[col] in (pl.Float32, pl.Float64) else pl.lit(0).alias(f"{col}_nan_cnt")),
            (pl.col(col).is_infinite().sum().alias(f"{col}_inf_cnt") if schema[col] in (pl.Float32, pl.Float64) else pl.lit(0).alias(f"{col}_inf_cnt")),
            
            pl.col(col).mean().alias(f"{col}_mean"),
            pl.col(col).var().alias(f"{col}_var"),
            pl.col(col).min().alias(f"{col}_min"),
            pl.col(col).quantile(0.25).alias(f"{col}_q25"),
            pl.col(col).median().alias(f"{col}_q50"),
            pl.col(col).quantile(0.75).alias(f"{col}_q75"),
            pl.col(col).max().alias(f"{col}_max"),
        ])
    
    for col in other_cols:
         expressions.append(pl.col(col).null_count().alias(f"{col}_null_cnt"))

    # 执行计算
    stats_result = lf.select(expressions).collect()

    # 5. 格式化结果为 DataFrame
    report_data = []
    
    for col in numeric_cols:
        null_cnt = stats_result[f"{col}_null_cnt"][0]
        nan_cnt = stats_result[f"{col}_nan_cnt"][0]
        inf_cnt = stats_result[f"{col}_inf_cnt"][0]
        
        row = {
            "Column": col,
            "Type": str(schema[col]),
            "Null (%)": null_cnt / total_rows,
            "NaN (%)": nan_cnt / total_rows,
            "Inf (%)": inf_cnt / total_rows,
            "Mean": stats_result[f"{col}_mean"][0],
            "Var": stats_result[f"{col}_var"][0],
            "Min": stats_result[f"{col}_min"][0],
            "25%": stats_result[f"{col}_q25"][0],
            "50%": stats_result[f"{col}_q50"][0],
            "75%": stats_result[f"{col}_q75"][0],
            "Max": stats_result[f"{col}_max"][0]
        }
        report_data.append(row)
        
    for col in other_cols:
        null_cnt = stats_result[f"{col}_null_cnt"][0]
        row = {
            "Column": col,
            "Type": str(schema[col]),
            "Null (%)": null_cnt / total_rows,
            "NaN (%)": 0.0, "Inf (%)": 0.0,
            "Mean": None, "Var": None, "Min": None, 
            "25%": None, "50%": None, "75%": None, "Max": None
        }
        report_data.append(row)

    df_report = pl.DataFrame(report_data)

    # 6. 打印列级报告
    pl.Config.set_tbl_rows(100)
    pl.Config.set_tbl_cols(12)
    pl.Config.set_fmt_str_lengths(20)
    df_report = df_report.sort("Null (%)", descending=True)

    print("\n" + "="*80)
    print(" 特征数据完整性报告 (按 Null % 降序排列)")
    print("="*80)
    print(df_report)

    # ==============================================================================
    # 7. 按日期分析缺失 (Null) 与 异常 (NaN)
    # ==============================================================================
    print("\n" + "="*80)
    print(" 按日期详细分析 (Top 10 Null & Top 10 NaN)")
    print("="*80)

    ignore_cols = {'dt', cfg.STOCK_COL}
    feature_cols = [c for c in schema.keys() if c not in ignore_cols]
    float_cols = [c for c in feature_cols if schema[c] in (pl.Float32, pl.Float64)]

    # 构建每日聚合表达式
    daily_aggs = [pl.len().alias("n_rows")]
    # Null 计数
    daily_aggs.extend([pl.col(c).null_count().alias(f"{c}__null") for c in feature_cols])
    # NaN 计数
    daily_aggs.extend([pl.col(c).is_nan().sum().alias(f"{c}__nan") for c in float_cols])

    print("正在聚合每日统计数据 (这可能需要几秒钟)...")
    daily_stats_df = lf.group_by("dt").agg(daily_aggs).collect()

    # --- 辅助函数：打印 Top 10 ---
    def print_top_problems(title, suffix, target_cols):
        print(f"\n>>> {title}")
        
        cols_with_suffix = [f"{c}{suffix}" for c in target_cols]
        if not cols_with_suffix:
            print("  (无相关列可检查)")
            return

        # 计算总数
        score_df = daily_stats_df.with_columns(
            daily_stats_df.select(cols_with_suffix).sum_horizontal().alias("total_score")
        )
        
        problem_days = score_df.filter(pl.col("total_score") > 0)
        
        if len(problem_days) == 0:
            print("  [OK] 未发现任何日期的相关数据异常。")
            return

        top_days = problem_days.sort("total_score", descending=True).head(10)
        
        print(f"{'日期':<12} | {'总数':<8} | {'占比(整体)':<10} | {'行数':<8} | {'主要问题列 (Top 5)'}")
        print("-" * 100)
        
        for row in top_days.iter_rows(named=True):
            dt_str = str(row['dt'])
            total = row['total_score']
            n_rows = row['n_rows']
            rate = total / (n_rows * len(target_cols)) if len(target_cols) > 0 else 0
            
            col_details = {}
            for c in target_cols:
                val = row.get(f"{c}{suffix}", 0)
                if val > 0:
                    col_details[c] = val
            
            sorted_cols = sorted(col_details.items(), key=lambda x: x[1], reverse=True)
            info = ", ".join([f"{k}({v})" for k, v in sorted_cols[:5]])
            if len(sorted_cols) > 5: info += ", ..."
            
            print(f"{dt_str:<12} | {total:<8} | {rate:<10.2%} | {n_rows:<8} | {info}")

    # 7.1 检查缺失值 (Null)
    print_top_problems("Top 10 缺失值 (Null) 最严重的日期", "__null", feature_cols)

    # 7.2 检查 NaN 值
    print_top_problems("Top 10 异常值 (NaN) 最严重的日期", "__nan", float_cols)

    # 8. 异常摘要警报
    print("\n" + "="*80)
    print(" 最终摘要")
    print("="*80)
    
    NULL_THRESHOLD = 0.05 
    INF_THRESHOLD = 0.0001 
    
    problem_cols = df_report.filter(
        (pl.col("Null (%)") > NULL_THRESHOLD) | 
        (pl.col("NaN (%)") > NULL_THRESHOLD) |
        (pl.col("Inf (%)") > INF_THRESHOLD)
    )
    
    if len(problem_cols) > 0:
        print(f"[!] 发现 {len(problem_cols)} 列存在潜在的数据质量问题 (详情见上表)：")
        for row in problem_cols.iter_rows(named=True):
            msgs = []
            if row["Null (%)"] > NULL_THRESHOLD: msgs.append(f"Null={row['Null (%)']:.2%}")
            if row["NaN (%)"] > NULL_THRESHOLD: msgs.append(f"NaN={row['NaN (%)']:.2%}")
            if row["Inf (%)"] > INF_THRESHOLD: msgs.append(f"Inf={row['Inf (%)']:.4%}")
            
            print(f" - {row['Column']:<20}: {', '.join(msgs)}")
    else:
        print("[OK] 所有列的缺失率和异常值均在安全阈值内。")

    print(f"\n检查完成，耗时: {time.time() - start_time:.2f} 秒")

if __name__ == "__main__":
    # 示例用法：
    # 1. 检查所有数据
    # check_data_integrity(data_path=cfg.L4_PLATINUM_FACTORVAE_DIR)
    
    # 2. 检查指定年份或日期段的数据
    check_data_integrity(
        data_path=cfg.L5_DIAMOND_FACTOR_DIR,
        start_date="2021-09-01",
        end_date="2025-12-04"
    )