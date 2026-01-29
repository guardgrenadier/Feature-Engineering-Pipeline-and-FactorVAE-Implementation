import polars as pl
import config as cfg
import os
from datetime import date

def check_decimal_vol_in_2025():
    target_dir = cfg.L2_SILVER_AGG_DIR
    print(f"正在检查目录: {target_dir}")
    
    # 1. 定义要检查的列
    # 根据报错，ovol 肯定是 float，我们也顺便检查 vol 和 cvol
    check_cols = ['vol', 'ovol', 'cvol']
    
    # 2. 构造 Schema Overrides
    #这是解决 SchemaError 的关键：强制 Polars 把所有量能列都当做 Float64 读取
    # 这样就能兼容 Int64 和 Float64 的文件，不会报错
    overrides = {col: pl.Float64 for col in check_cols}

    try:
        q = pl.scan_parquet(
            os.path.join(target_dir, "**/*.parquet"),
            hive_partitioning=True,
            schema_overrides=overrides  # <--- 关键修复：强制统一类型
        )
    except Exception as e:
        print(f"读取数据失败: {e}")
        return

    # 3. 过滤 2025 年的数据
    q_2025 = q.filter(pl.col("dt") >= date(2025, 1, 1))

    # 4. 获取实际存在的列名 (修复 PerformanceWarning)
    available_cols = q_2025.collect_schema().names()
    
    # 5. 构建检查表达式
    # 检查哪些列的小数部分不为0
    check_exprs = []
    cols_to_select = ['dt', cfg.STOCK_COL]
    
    for col_name in check_cols:
        if col_name in available_cols:
            cols_to_select.append(col_name)
            # 逻辑：小数部分 > 0.000001 视为有小数
            # abs() 防止负数
            check_exprs.append(
                (pl.col(col_name).abs() % 1 > 1e-6).alias(f"{col_name}_is_decimal")
            )

    if not check_exprs:
        print("未找到需要检查的量能列。")
        return

    # OR 逻辑：只要任意一列有小数，就选出来
    combined_check = pl.any_horizontal(check_exprs)

    # 6. 筛选异常行
    abnormal_rows = q_2025.filter(combined_check).select(
        cols_to_select + check_exprs # 同时选出原始值和布尔标记
    )

    print("正在执行计算（Collecting）... 这可能需要一点时间")
    
    # 7. 执行并收集结果
    try:
        df_abnormal = abnormal_rows.collect()
    except Exception as e:
        print(f"计算过程中发生错误: {e}")
        print("提示：如果依然报 Schema 错误，请尝试只读取 2025 年的子目录。")
        return

    # 8. 输出分析报告
    count = len(df_abnormal)
    
    print("-" * 50)
    print(f"检查结果 (2025年):")
    
    if count == 0:
        print("✅ 神奇... 强制转为Float后未发现小数位不为0的情况。")
        print("这说明数据虽然存成了 Float 类型，但数值本身可能还是整数（例如 100.0）。")
    else:
        print(f"⚠️ 发现 {count} 行数据的量能字段包含小数！")
        print("-" * 50)
        print("前 20 条异常数据示例：")
        print(df_abnormal.head(20))
        
        output_file = "abnormal_l2_vol_2025.csv"
        #df_abnormal.write_csv(output_file)
        #print(f"\n详细异常列表已保存至: {output_file}")

if __name__ == "__main__":
    check_decimal_vol_in_2025()