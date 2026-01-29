import polars as pl
import os
import sys
import glob
import config as cfg

q_l1_daily = pl.scan_parquet(
        os.path.join(cfg.L1_BRONZE_DAILY_DIR, '**/*.parquet'),
        hive_partitioning=True
    )

print(q_l1_daily.collect_schema())

q_l2_agg = pl.scan_parquet(
        os.path.join(cfg.L2_SILVER_AGG_DIR, '**/*.parquet'),
        hive_partitioning=True
    )

print(q_l2_agg.collect_schema())
    
q_l2_ind = pl.scan_parquet(
    os.path.join(cfg.L2_SILVER_INDUSTRY_DAILY_MAP_DIR, '**/*.parquet'),
    hive_partitioning=True
)

print(q_l2_ind.collect_schema())

# 包括中信行业指数和市场指数
q_l3_index = pl.scan_parquet(
    os.path.join(cfg.L3_GOLD_INDEX_FEATURES_DIR, '**/*.parquet'),
    hive_partitioning=True
)

print(q_l3_index.collect_schema())