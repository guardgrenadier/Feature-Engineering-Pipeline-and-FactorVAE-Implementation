import polars as pl
import os
import config as cfg


lf = pl.scan_parquet(os.path.join(cfg.L4_PLATINUM_FACTORVAE_DIR, '**/*.parquet'),
        hive_partitioning=True)

schema = lf.collect_schema().names()


name_1d = [col for col in schema if '20d' in col]
print(name_1d)