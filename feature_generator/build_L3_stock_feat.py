import polars.selectors as cs
import polars as pl
import os
import sys
import glob
import config as cfg
from engines.expression_engine import parse_expression_to_polars, get_dates_to_process, build_citic_level_info
from engines.batch_processor import run_yearly_batch_job
from datetime import datetime, timedelta, date


### ====== 全量重建耗时：108s ======
def build_L3_stock_features_logic(start_date: date, end_date: date) -> pl.LazyFrame:
    """
    定义 L3 的核心计算图 (Lazy)。该函数会被 batch_processor 按年份循环调用。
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
    
    # 读取日线行情，分钟聚合行情，中信行业映射，行业指数+市场指数行情特征 
    q_l1_daily = pl.scan_parquet(
        os.path.join(cfg.L1_BRONZE_DAILY_DIR, '**/*.parquet'),
        hive_partitioning=True
    ).filter(scan_filter
    ).with_columns(cs.decimal().cast(pl.Float64))  # 转换decimal类型
    
    q_l2_agg = pl.scan_parquet(
        os.path.join(cfg.L2_SILVER_AGG_DIR, '**/*.parquet'),
        hive_partitioning=True
    ).filter(scan_filter).drop('dt')
    
    q_l2_ind = pl.scan_parquet(
        os.path.join(cfg.L2_SILVER_INDUSTRY_DAILY_MAP_DIR, '**/*.parquet'),
        hive_partitioning=True
    ).filter(scan_filter).drop('dt')
    
    # 包括中信行业指数和市场指数
    q_l3_index = pl.scan_parquet(
        os.path.join(cfg.L3_GOLD_INDEX_FEATURES_DIR, '**/*.parquet'),
        hive_partitioning=True
    ).filter(scan_filter).drop('dt')

    ### join数据
    #
    q_joined = q_l1_daily.join(
        q_l2_agg, on=[cfg.DATE_COL, cfg.STOCK_COL], how='left'
    ).join(
        q_l2_ind, on=[cfg.DATE_COL, cfg.STOCK_COL], how='left'
    )
    # 指数数据仅保留特征
    index_cols_keep = []
    for stage in cfg.INDEX_FACTOR_STAGES:
        for name, _ in stage.items():
            index_cols_keep.append(name)
    # join 中信行业指数行情
    citic_level_info = build_citic_level_info(cfg.L1_BRONZE_CITIC_MENBER_PATH)
    join_keys = [cfg.DATE_COL, cfg.STOCK_COL] # 两个链接键
    for level, members in citic_level_info.items():
        q_level_citic = q_l3_index.filter(
            pl.col(cfg.STOCK_COL).is_in(members)
        ).select(
            pl.col(join_keys),
            *[pl.col(c).alias(f"citic{level}index_{c}") for c in index_cols_keep]
        )
        q_joined = q_joined.join(
            q_level_citic, left_on=[cfg.DATE_COL, f'{level}_code'], right_on=[cfg.DATE_COL, cfg.STOCK_COL], how='left'
        )
    # join市场指数
    # 一个链接键
    for index in cfg.MARKET_INDEX_LIST:
        q_single_index = q_l3_index.filter(
            pl.col(cfg.STOCK_COL) == index
        ).select(
            pl.col(cfg.DATE_COL),
            *[pl.col(c).alias(f"{c}_{index}") for c in index_cols_keep]
        )
        q_joined = q_joined.join(
            q_single_index, on=cfg.DATE_COL, how='left'
        )

    ### 2. 排序 (Sort)
    #
    q_final = q_joined.sort([cfg.STOCK_COL, cfg.DATE_COL])

    ### 3. 应用配置中的表达式
    #
    for stage_expressions in cfg.STOCK_FACTOR_STAGES:
        # 解析当前阶段的表达式
        polars_expressions = []
        for name, expr in stage_expressions.items():
            polars_expressions.append(
                parse_expression_to_polars(expr).cast(pl.Float64).alias(name) ### !!! 显式cast Float64 确保鲁棒性
            )
            
        q_final = q_final.with_columns(polars_expressions)
  
    return q_final

def main_build_L3_stock_features(force_full_run: bool = False):
    # 直接调用通用引擎
    run_yearly_batch_job(
        job_name="L3 GOLD Stock Features",
        source_dir=cfg.L1_BRONZE_DAILY_DIR, # 以日线为基准确定有哪些交易日
        target_dir=cfg.L3_GOLD_STOCK_FEATURES_DIR,
        computation_logic_fn=build_L3_stock_features_logic, 
        force_full_run=force_full_run,
        buffer_days=180 
    )

if __name__ == '__main__':
    main_build_L3_stock_features(force_full_run=True)