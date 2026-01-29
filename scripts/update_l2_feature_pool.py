import sys
import os
import polars as pl
# 添加项目根目录到 Path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.factor_registry import AssetType
from engines.compute_engine import ComputeEngine
import argparse


def main():
    parser = argparse.ArgumentParser(description="L2 特征池更新入口")
    
    # 核心参数
    parser.add_argument("--category", type=str, required=True, help="要计算的因子分类 (如 momentum)")
    parser.add_argument("--asset", type=str, required=True, choices=["stock", "index"], help="资产类型")
    parser.add_argument("--chunking", type=str, default="yes", choices=["yes", "no"], required=True, help="是否按年分块")
    # 时间参数
    parser.add_argument("--start_year", type=int, default=2015)
    parser.add_argument("--end_year", type=int, default=2025)
    
    args = parser.parse_args()
    asset_enum = AssetType.STOCK if args.asset == "stock" else AssetType.INDEX
    is_chunking = (args.chunking == "yes")

    # --- 开启全局 StringCache (至关重要) ---
    # 这保证了股票代码在 Join 时对应的整数 ID 是一致的
    with pl.StringCache():
        engine = ComputeEngine()
        
        engine.run_category(
            category=args.category,
            start_year=args.start_year,
            end_year=args.end_year,
            asset_type=asset_enum,
            chunking=is_chunking
        )

if __name__ == "__main__":
    main()

# python scripts/update_l2_feature_pool.py --asset stock --category momentum_basic --start_year 2015 --end_year 2025 --chunking no
# python scripts/update_l2_feature_pool.py --asset index --category momentum --start_year 2015 --end_year 2025 --chunking no  
# python scripts/update_l2_feature_pool.py --asset stock --category minute_ret --start_year 2015 --end_year 2025 --chunking yes