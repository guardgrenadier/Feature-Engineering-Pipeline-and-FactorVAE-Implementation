from config import settings
import os

# 数据源目录
# Key: 数据源唯一标识 (Table Name in SQL)
DATA_CATALOG = {
    # =========================================================
    # 1. 行业/板块映射表 (Event Table)
    # 类型: ASOF JOIN
    # =========================================================
    "info_citic_map": {
        "type": "event_map",
        "path": os.path.join(settings.L1_INFO, "citic_member_all.parquet"),
        "is_hive": False,
        # SQL 构建元数据
        "join_keys": [settings.STOCK_COL],  # ON t1.stock_code = t2.stock_code
        "time_col_in": "in_date",           # AND t1.date >= t2.in_date
        "time_col_out": "out_date"          # WHERE t1.date <= t2.out_date
    },

    # =========================================================
    # 2. 市场基准指数 (Benchmark Broadcast)
    # 类型: LEFT JOIN (On Date Only)
    # =========================================================
    "benchmark_csi300": {
        "type": "benchmark",
        # 这里既可以是 L1 原始行情，也可以是 L2 计算好的特征
        # 建议指向 L2 Index Pool 以复用计算结果
        "filter": f"{settings.INDEX_COL} = '000300.SH'", # SQL WHERE 条件
        "join_keys": [settings.DATE_COL]
    },

    "benchmark_market": {
        "type": "benchmark",
        "filter": f"{settings.INDEX_COL} = '000001.SH'", # SQL WHERE 条件
        "join_keys": [settings.DATE_COL]
    },

    # =========================================================
    # 3. 行业指数行情 (Index Join)
    # 类型: LEFT JOIN (On Date + IndexCode)
    # =========================================================
    "index_citic_daily": {
        "type": "index_table",
        # 这里不写具体的 index_code，因为它是通过左表的 mapping 列关联的
        "join_keys": [settings.DATE_COL, settings.INDEX_COL] 
    }
}