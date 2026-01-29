import polars as pl
import os
import sys
import glob
import config as cfg
from engines.expression_engine import parse_expression_to_polars, get_dates_to_process, build_citic_level_info
from datetime import datetime, timedelta
import pyarrow.dataset as ds

'''
for stage_expressions in cfg.FEAT_PROCESS_STAGES: 
    for name, expr in stage_expressions.items():
        print(parse_expression_to_polars(expr))
'''

print(parse_expression_to_polars('div(vol, ts_mean(delay(vol, 1), 5))'))