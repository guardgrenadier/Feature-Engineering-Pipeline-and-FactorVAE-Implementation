import polars as pl
import polars.selectors as cs
import os
import sys
import glob
import config as cfg
from engines.expression_engine import parse_expression_to_polars, get_dates_to_process, build_citic_level_info
from engines.batch_processor import run_yearly_batch_job
from datetime import datetime, timedelta, date


def build_L4_processed_features_logic(start_date: date, end_date: date) -> pl.LazyFrame:
    """
    定义 L4 的核心计算图 (Lazy)。该函数会被 batch_processor 按年份循环调用。
    Args:
        start_date: 本次批次加载的起始日期 (已包含 buffer)
        end_date:   本次批次加载的结束日期
    Returns:
        构图完成的 LazyFrame
    """
    # 构建批次计算图
    print(f"开始构建批次（{start_date} -- {end_date}）计算图...")

    ### 1. 构建 Lazy 读取器 (带 Filter 下推,只扫描当前窗口期的文件，极大降低 IO 和内存)
    #
    scan_filter = (pl.col('dt') >= start_date) & (pl.col('dt') <= end_date)
    
    q_l3_feat = pl.scan_parquet(
        os.path.join(cfg.L3_GOLD_STOCK_FEATURES_DIR, '**/*.parquet'),
        hive_partitioning=True
    ).filter(scan_filter).with_columns(cs.decimal().cast(pl.Float64))  # 转换decimal类型

    ### 2. 排序 (Sort)
    #
    q_final = q_l3_feat.sort([cfg.STOCK_COL, cfg.DATE_COL])

    ### 3. 应用配置中的表达式
    #
    keep_cols = []  # 收集需要保留的列名
    
    for stage_expressions in cfg.FEAT_PROCESS_STAGES:
        # 解析当前阶段的表达式
        polars_expressions = []
        for name, expr in stage_expressions.items():
            polars_expressions.append(
                parse_expression_to_polars(expr).cast(pl.Float64).alias(name)  ### !!! 显式cast Float64 确保鲁棒性
            )
            keep_cols.append(name) # 记录新生成的特征名
            
        q_final = q_final.with_columns(polars_expressions)

    ### 4. 筛选列，只输出必要的 ID 列和计算出的特征列，丢弃 L3 的原始列以节省空间
    # 
    final_cols = list(set(keep_cols))  # 使用set实现unique避免列名重复
    q_final = q_final.select(
        pl.col(cfg.DATE_COL),
        pl.col(cfg.STOCK_COL),
        pl.col(final_cols),
        pl.col('dt')
        )
    q_final = q_final.select(pl.all().exclude("^temp_.*$"))
    
    return q_final

def main_build_L4_processed_features(force_full_run: bool = False):
    # 直接调用通用引擎
    run_yearly_batch_job(
        job_name="L4 Platinum Features",
        source_dir=cfg.L1_BRONZE_DAILY_DIR, # 以日线为基准确定有哪些交易日
        target_dir=cfg.L4_PLATINUM_PROCESSED_FEAT_DIR,
        computation_logic_fn=build_L4_processed_features_logic, # 传入回调函数
        force_full_run=force_full_run,
        buffer_days=180 
    )

if __name__ == '__main__':
    main_build_L4_processed_features(force_full_run=True)