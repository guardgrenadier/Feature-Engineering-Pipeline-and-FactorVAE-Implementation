# build_L2_agg_minutes.py
import polars as pl
import polars.selectors as cs
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import config as cfg
from engines.aggregation_engine import parse_agg_expression_to_polars 
from datetime import datetime, timedelta, date

### ====== 全量重建：80s ======
def process_single_date_partition(l1_partition_dir: str):
    """
    处理单个日期的分钟数据：
    读取 L1 -> 按 stock_code 聚合 -> 写入 L2
    """
    ### 读取单个日期文件
    #
    date_str_with_prefix = os.path.basename(l1_partition_dir) # "dt=..."
    date_str = date_str_with_prefix.split('=')[-1]
    raw_file_path = os.path.join(l1_partition_dir, 'data.parquet') ### !!! 目前硬编码'data.parquet'
    
    if not os.path.exists(raw_file_path):
        return date_str, "Skipped: No data.parquet"
    
    # 转换decimal类型
    q_minute = pl.scan_parquet(raw_file_path)
    q_minute = q_minute.with_columns(
        cs.decimal().cast(pl.Float64)
    )

    ### 解析表达式
    #
    for stage_expressions in cfg.MINUTE_AGG_FACTOR_EXPRESSIONS:
        # 解析当前阶段的表达式
        polars_expressions = []
        for name, expr in stage_expressions.items():
            polars_expressions.append(
                parse_agg_expression_to_polars(expr).cast(pl.Float64).alias(name)  ### !!! 显式cast Float64 确保鲁棒性
            )

    # 按股票分组计算，并生成交易日列
    q_final = q_minute.sort([cfg.STOCK_COL, cfg.DATETIME_COL])
    q_final = q_final.group_by(cfg.STOCK_COL, maintain_order=True).agg(polars_expressions) # 这里groupby！！！

    # 增加交易日列
    q_write = q_final.with_columns(
        pl.lit(date_str).str.to_date('%Y-%m-%d').alias(cfg.DATE_COL).cast(pl.Datetime)
    ).sort(cfg.STOCK_COL)

    ### 按日期分区保存
    #
    output_dir = os.path.join(cfg.L2_SILVER_AGG_DIR, date_str_with_prefix)
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, 'data.parquet')

    q_write.sink_parquet(
                output_path,
            )

    return date_str, "Success"

def main_build_L2_agg(force_full_run: bool = False):
    os.makedirs(cfg.L2_SILVER_AGG_DIR, exist_ok=True)
    ### 发现所有L1的日期分区
    #
    l1_partitions = glob.glob(os.path.join(cfg.L1_BRONZE_MINUTE_DIR, 'dt=*'))
    if not l1_partitions:
        print(f"错误：在 L1 {cfg.L1_BRONZE_MINUTE_DIR} 中没有找到 'dt=' 分区。")
        return
    l1_partition_paths = {os.path.basename(p): p for p in l1_partitions}
    l1_dates_set = set(l1_partition_paths.keys())
    
    ### 判断全量重建/增量更新
    #
    partitions_to_process_paths = []

    if force_full_run:
        # 全量重建
        print("L2 Agg Build: 启动全量重建...")
        partitions_to_process_paths = list(l1_partition_paths.values())
    else:
        # 增量更新，发现所有L2的日期分区
        l2_partitions = glob.glob(os.path.join(cfg.L2_SILVER_AGG_DIR, 'dt=*'))
        l2_dates_set = {os.path.basename(p) for p in l2_partitions}

        # 计算需要处理的日期 (L1有, L2没有)
        dates_to_process = l1_dates_set - l2_dates_set
        
        if not dates_to_process:
            print("L2 Agg Build: 无需更新，已是最新。")
            return
        print(f"L2 Agg Build: 发现 {len(dates_to_process)} 个新日期分区需要处理...")
        partitions_to_process_paths = [l1_partition_paths[date_str] for date_str in dates_to_process]
        
    ### 开始计算
    #
    results = []
    with ProcessPoolExecutor(max_workers=12) as executor:
        futures = {
            executor.submit(process_single_date_partition, path): path 
            for path in partitions_to_process_paths
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc="Building L2 Agg Layer"):
            results.append(future.result())
    print("\n--- L2 分钟聚合 构建完成 ---")

if __name__ == '__main__':
    is_full_run = cfg.IS_FULL_RUN
    main_build_L2_agg(force_full_run=is_full_run)