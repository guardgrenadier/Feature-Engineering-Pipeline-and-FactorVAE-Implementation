import polars as pl
import os
import glob
from tqdm.auto import tqdm
import shutil

# 引入配置以获取路径
import FactorVAE_config as cfg

# ================= 配置 =================
JOIN_KEYS = [cfg.DATE_COL, cfg.STOCK_COL]
# =======================================

def main():
    print(f"=======================================================")
    print(f"开始合并因子文件并执行 Hive 分区存储")
    print(f"输入目录: {cfg.FACTOR_INFERENCE_DIR}")
    print(f"输出目录: {cfg.L4_PLATINUM_FACTORVAE_DIR}")
    print(f"=======================================================")

    # 1. 扫描文件
    parquet_files = sorted(glob.glob(os.path.join(cfg.FACTOR_INFERENCE_DIR, "*.parquet")))
    if not parquet_files:
        print(f"错误: 在 {cfg.FACTOR_INFERENCE_DIR} 下未找到任何 .parquet 文件。")
        return

    print(f"检测到 {len(parquet_files)} 个因子文件，准备合并...")

    # 2. 读取并合并
    # 策略：以第一个文件为基准 (Base)，后续文件不断 Left Join 进来
    # 这样可以确保日期和股票代码对齐
    
    # 读取第一个文件初始化 merged_df
    first_file = parquet_files[0]
    first_name = os.path.splitext(os.path.basename(first_file))[0]
    
    print(f"正在初始化基准表 ({first_name})...")
    
    merged_df = pl.read_parquet(first_file).rename(
            {"factor_value": first_name}
        ).with_columns(
            pl.col(first_name).cast(pl.Float64),
        )

    # 循环处理剩余文件
    for f in tqdm(parquet_files[1:], desc="Merging Factors"):
        file_name = os.path.basename(f)
        col_name = os.path.splitext(file_name)[0] # 去除 .parquet 后缀
        
        # 读取当前文件，只保留 key 和 value，并重命名
        current_df = pl.read_parquet(f).select([
            pl.col(cfg.DATE_COL),
            pl.col(cfg.STOCK_COL),
            pl.col("factor_value").alias(col_name).cast(pl.Float64)
        ])
        
        # 执行 Join
        # validate='1:1' 确保没有重复键，保证数据完整性
        merged_df = merged_df.join(
            current_df, 
            on=JOIN_KEYS, 
            how="left",
            coalesce=True 
        )

    print(f"\n合并完成！数据形状: {merged_df.shape}")

    # 3. Hive 分区保存
    print(f"正在按日期 (dt) 进行 Hive 分区写入...")
    os.makedirs(cfg.L4_PLATINUM_FACTORVAE_DIR, exist_ok=True)

    df_write = merged_df.with_columns(
        pl.col(cfg.DATE_COL).cast(pl.Datetime),
        pl.col(cfg.STOCK_COL).cast(pl.String),
        pl.col(cfg.DATE_COL).alias('dt').cast(pl.Date)
    )

    # 使用 Polars 的分区写入功能
    df_write.write_parquet(
        pl.PartitionByKey(
            base_path=cfg.L4_PLATINUM_FACTORVAE_DIR, 
            by=['dt']
            ),
        mkdir=True
    )

    print(f"=======================================================")
    print(f"处理成功！")
    print(f"数据已保存在: {cfg.L4_PLATINUM_FACTORVAE_DIR}")
    print(f"=======================================================")

if __name__ == "__main__":
    main()