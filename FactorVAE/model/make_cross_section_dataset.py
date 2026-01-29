import pandas as pd
import numpy as np
import polars as pl
import h5py
import os
import sys
from tqdm.auto import tqdm

# 加载项目根目录
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# 导入现有的数据处理逻辑
from FactorVAE.model.dataset import TSDatasetH, DateGroupedBatchSampler
from FactorVAE import model_config as m_cfg
from FactorVAE import dataset_config as d_cfg
from config import settings

def materialize_to_hdf5(data, step_len, start, end, output_h5_path):
    """
    使用 TSDatasetH 逻辑迭代所有截面，并将结果存入 HDF5。
    """
    print(f"开始处理数据从 {start} 到 {end}...")
    
    # 1. 使用 TSDatasetH 的 sampler 抽样逻辑
    dataset = TSDatasetH(data,
                         step_len=step_len,
                         start=start,
                         end=end,
                         fillna_type='ffill') 
    
    # 2. 初始化 Sampler (会在内部自动完成 groupby)
    sampler = DateGroupedBatchSampler(dataset, shuffle=False)
    
    print(f"找到 {len(sampler)} 个截面（天）...")

    # 3. 打开 HDF5 文件并迭代保存
    with h5py.File(output_h5_path, 'w') as f:
        sorted_dates = sorted(sampler.all_dates)  # 按时间排序
        
        for date in tqdm(sorted_dates, desc=f"保存到 {output_h5_path}"):
            day_indices = sampler.get_indices_by_date(date)
            data_np, _ = dataset[day_indices] # data 是 (N_stocks, seq_len, features)
            
            if data_np.shape[0] == 0:
                continue

            # 获取当天的 instrument IDs
            day_instruments_all = sampler.subset_index[day_indices].get_level_values('instrument').to_numpy()
            
            # --- 过滤 NaN 样本 ---
            # 检查序列的第一个时间步 [:, 0, :] 是否有 nan
            nan_at_start_mask = np.isnan(data_np[:, 0, :]).any(axis=1)
            valid_mask = ~nan_at_start_mask

            filtered_data_np = data_np[valid_mask]
            filtered_instruments_np = day_instruments_all[valid_mask]

            # 5. 将该截面数据存入 HDF5，使用日期 (YYYY-MM-DD) 作为 key
            if filtered_data_np.shape[0] > 0:
                date_key = str(date.date())
                grp = f.create_group(date_key) 
                grp.create_dataset("data", data=filtered_data_np, compression="gzip")
                grp.create_dataset("instruments", data=filtered_instruments_np.astype('S'), compression="gzip")

    print(f"成功保存预处理数据到: {output_h5_path}")


def main():
    print(f"\n>>> [Polars] 正在读取模型专属 L3 数据 (目录: {m_cfg.L3_DATA_DIR})...")

    # 1. 构建 LazyFrame 扫描器
    # 针对模型专属的 L3 目录进行扫描即可，无需再进行复杂的 Join
    lf_merged = pl.scan_parquet(os.path.join(m_cfg.L3_DATA_DIR, "**/*.parquet"))

    # 2. 谓词下推 (时间窗口)
    # 取全集，物化时再切分
    start_date = "2015-01-01"
    end_date = "2025-12-31"
    
    date_filter = (pl.col(settings.DATE_COL) >= pl.lit(start_date).str.to_date()) & \
                  (pl.col(settings.DATE_COL) <= pl.lit(end_date).str.to_date())
    
    lf_merged = lf_merged.filter(date_filter)

    # 3. 投影下推与列排序
    target_features = m_cfg.MODEL_FEATURE_LIST
    target_labels = m_cfg.MODEL_LABEL_LIST
    
    JOIN_KEYS = [settings.DATE_COL, settings.STOCK_COL]
    final_select_cols = JOIN_KEYS + target_features + target_labels

    lf_final = lf_merged.select(final_select_cols)

    # 4. 数据清洗 (Drop Nulls)
    lf_final = lf_final.fill_nan(None).drop_nulls()

    # 5. 严格排序
    lf_final = lf_final.sort([settings.DATE_COL, settings.STOCK_COL])

    # 6. 执行计算 (Collect) 并转为 Pandas
    print(f">>> [Polars] 开始执行 collect (Features: {len(target_features)}, Labels: {len(target_labels)})...")
    df_pandas = lf_final.collect().to_pandas()
    
    # 7. 设置索引适配 TSDatasetH
    df_pandas[settings.DATE_COL] = pd.to_datetime(df_pandas[settings.DATE_COL])
    df_pandas.rename(columns={settings.DATE_COL: 'datetime', settings.STOCK_COL: 'instrument'}, inplace=True)
    df_pandas = df_pandas.set_index(['datetime', 'instrument'])
  
    # 8. 验证列顺序
    expected_cols = target_features + target_labels
    if df_pandas.columns.tolist() != expected_cols:
        raise ValueError("严重错误：最终 DataFrame 的列顺序与 Config 不匹配！")
    else:
        print(">>> 列顺序验证通过。")

    # 9. 执行物化任务
    materialized_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'materialized_dataset/')
    os.makedirs(materialized_dir, exist_ok=True)

    # 设置物化任务范围
    tasks = [
        #("train", "2015-01-01", "2021-12-31"),
        ("valid", "2023-02-01", "2023-12-31"),
        #("test",  "2022-02-01", "2025-08-31")
    ]

    for task_name, start_date, end_date in tasks:
        print(f'开始物化{task_name}集:')
        output_path = os.path.join(
            materialized_dir, 
            f"{task_name}_{len(target_features)}feat_{len(target_labels)}label_seq{m_cfg.SEQ_LEN}_{start_date}_{end_date}.h5"
        )
        
        materialize_to_hdf5(
            df_pandas,
            step_len=m_cfg.SEQ_LEN,
            start=start_date,
            end=end_date,
            output_h5_path=output_path
        )

    print("\n--- 所有数据物化完毕！ ---")


if __name__ == "__main__":
    main()