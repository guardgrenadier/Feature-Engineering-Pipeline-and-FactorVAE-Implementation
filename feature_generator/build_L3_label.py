# build_L3_stock_features.py
import polars as pl
import polars.selectors as cs
import os
import sys
import glob
import config as cfg
from engines.expression_engine import parse_expression_to_polars, get_dates_to_process, build_citic_level_info
from datetime import datetime, timedelta, date
from engines.batch_processor import run_yearly_batch_job
import shutil

def rollback_recent_data(target_dir: str, days_to_rollback: int):
    """
    增量更新前，强制删除最近 N 天的目标数据。
    这使得 batch_processor 能够重新识别这些日期为"缺失"，从而触发重新计算。
    这样可以补全之前因为缺少未来数据而导致 Label 为 Null 的记录。
    """
    if not os.path.exists(target_dir):
        return

    # 1. 找到所有已存在的日期分区
    partitions = glob.glob(os.path.join(target_dir, "dt=*"))
    if not partitions:
        return
    
    # 解析日期
    partition_dates = []
    for p in partitions:
        try:
            d_str = p.split("dt=")[-1]
            d_date = datetime.strptime(d_str, "%Y-%m-%d").date()
            partition_dates.append((d_date, p))
        except:
            continue
            
    if not partition_dates:
        return

    # 2. 确定回滚范围
    # 找到已有的最新日期
    max_date = max([x[0] for x in partition_dates])
    cutoff_date = max_date - timedelta(days=days_to_rollback)
    
    print(f"--- 回滚检查 ---")
    print(f"最新数据日期: {max_date}")
    print(f"回滚截止日期: {cutoff_date} (重算此日期之后的所有标签)")

    # 3. 删除分区文件
    remove_count = 0
    for d_date, p_path in partition_dates:
        if d_date >= cutoff_date:
            try:
                shutil.rmtree(p_path)
                remove_count += 1
            except Exception as e:
                print(f"删除分区失败 {p_path}: {e}")
    
    if remove_count > 0:
        print(f"已删除 {remove_count} 个近期分区，准备重新计算以补全未来收益率标签。")
    else:
        print("没有需要回滚的分区。")

def build_L3_stock_labels_logic(start_date: date, end_date: date) -> pl.LazyFrame:
    """
    定义 L3 label 的核心计算图 (Lazy)。该函数会被 batch_processor 按年份循环调用。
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
    
    q_l1_daily = pl.scan_parquet(
        os.path.join(cfg.L3_GOLD_STOCK_FEATURES_DIR, '**/*.parquet'),
        hive_partitioning=True
    ).filter(scan_filter).with_columns(cs.decimal().cast(pl.Float64))  # 转换decimal类型

    ### 2. 排序 (Sort)
    #
    q_final = q_l1_daily.sort([cfg.STOCK_COL, cfg.DATE_COL])

    ### 3. 应用配置中的表达式
    #
    keep_cols = []  # 收集需要保留的列名
    
    for stage_expressions in cfg.LABEL_STAGES:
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

def main_build_L3_stock_labels(force_full_run: bool = False):
    if not force_full_run:
        rollback_recent_data(cfg.L3_GOLD_STOCK_LABEL_DIR, days_to_rollback=LOOK_AHEAD_BUFFER_DAYS)

    # 直接调用通用引擎
    run_yearly_batch_job(
        job_name="L3 Gold Labels",
        source_dir=cfg.L1_BRONZE_DAILY_DIR, # 以日线为基准确定有哪些交易日
        target_dir=cfg.L3_GOLD_STOCK_LABEL_DIR,
        computation_logic_fn=build_L3_stock_labels_logic, # 传入回调函数
        force_full_run=force_full_run,
        buffer_days=180 
    )


if __name__ == '__main__':
    LOOK_AHEAD_BUFFER_DAYS = 60
    main_build_L3_stock_labels(force_full_run=True)