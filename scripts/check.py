import polars as pl
import os
import time
import sys
# 添加项目根目录到 Path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import settings, factor_registry



path = os.path.join(settings.L2_FEATURE_POOL, 'category=alpha_test')

lf = pl.scan_parquet(os.path.join(path, "**/*.parquet"))
df = lf.collect()
print(df.null_count())