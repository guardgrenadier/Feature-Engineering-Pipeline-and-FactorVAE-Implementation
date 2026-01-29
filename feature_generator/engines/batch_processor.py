# --- START OF FILE engines/batch_processor.py ---
import polars as pl
import os
import gc
from datetime import timedelta, date
from typing import Callable, Any
from engines.expression_engine import get_dates_to_process
import config as cfg

def run_yearly_batch_job(
    job_name: str,
    source_dir: str, 
    target_dir: str,
    computation_logic_fn: Callable[[date, date], pl.LazyFrame],
    force_full_run: bool = False,
    buffer_days: int = 180
):
    """
    通用的按年循环批处理执行器。
    Args:
        job_name: 任务名称（用于打印日志）
        source_dir: 原始数据目录（用于比对缺失日期）
        target_dir: 目标输出目录
        computation_logic_fn: 用户定义的回调函数。
                              接收参数 (load_start_date, load_end_date)，返回构建好的 pl.LazyFrame（未执行 sink 之前）。
        force_full_run: 是否强制全量重跑
        buffer_days: 向前追溯的缓冲天数（默认半年/180天）
    """
    print(f"\n=== [{job_name}] 任务启动 (按年分批, Buffer={buffer_days}天) ===")
    
    # 1. 获取任务列表
    _, dates_to_process_date = get_dates_to_process(
        force_full_run=force_full_run,
        source_dir=source_dir,
        target_dir=target_dir
    )
    
    if not dates_to_process_date:
        print(f"[{job_name}] 无需更新。")
        return

    # 2. 按年份分组日期
    dates_by_year = {}
    for d in dates_to_process_date:
        if d.year not in dates_by_year:
            dates_by_year[d.year] = []
        dates_by_year[d.year].append(d)
    
    sorted_years = sorted(dates_by_year.keys())
    print(f"[{job_name}] 待处理年份: {sorted_years}")

    # 3. 循环年份处理
    os.makedirs(target_dir, exist_ok=True)
    
    for year in sorted_years:
        year_dates = dates_by_year[year]
        if not year_dates:
            continue
            
        target_start_date = min(year_dates)
        target_end_date = max(year_dates)
        
        # 计算包含缓冲区的加载范围
        # load_start = 目标最早日期 - buffer
        load_start_date = target_start_date - timedelta(days=buffer_days)
        load_end_date = target_end_date # 加载结束时间等于目标结束时间即可
        
        print(f"\n>>> 正在处理: {year} 年数据")
        print(f"    目标区间: {target_start_date} ~ {target_end_date}")
        print(f"    加载区间: {load_start_date} ~ {load_end_date} (含缓冲)")
        
        try:
            # --- A. 调用用户自定义的计算逻辑 ---
            # 这一步只构建 LazyFrame，不执行计算
            q_with_logic = computation_logic_fn(load_start_date, load_end_date)
            
            # --- B. 核心优化：再次过滤 ---
            # 用户逻辑计算出的结果包含了缓冲区数据，我们在写入前必须切掉缓冲区，
            # 只保留属于当前年份（目标区间）的数据。
            q_write = q_with_logic.filter(
                (pl.col('dt') >= target_start_date) & 
                (pl.col('dt') <= target_end_date)
            )
            
            # --- C. 执行流式写入 ---
            # maintain_order=False 可以加速写入，因为我们在逻辑里已经排过序了，
            # 或者 Hive 分区本身就是物理隔离的。
            df_write = q_write.collect()
            df_write.write_parquet(
                pl.PartitionByKey(
                base_path=target_dir, 
                by=['dt']
                ),
                mkdir=True
            )

            print(f"    [√] {year} 年写入完成。")
            
        except Exception as e:
            print(f"    [!!!] {year} 年处理失败: {e}")
            continue
            
        # --- D. 内存清理 ---
        # 强制垃圾回收，释放 Polars 内部可能缓存的内存页
        #gc.collect()

    print(f"\n=== [{job_name}] 全部任务结束 ===")