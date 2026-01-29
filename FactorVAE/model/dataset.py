import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, TensorDataset, Sampler
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
import time
import datetime
import random
from tqdm.auto import tqdm

import numpy as np
import pandas as pd
import torch
import bisect
from torch.utils.data import Dataset



def np_ffill(arr):
    """
    NumPy-based forward fill function.
    Fills NaN values in an array with the previous value.

    Parameters:
    - arr: np.array

    Returns:
    - np.array, forward fill
    """
    mask = np.isnan(arr)
    idx = np.where(~mask, np.arange(mask.shape[0]), 0)
    np.maximum.accumulate(idx, axis=0, out=idx)
    out = arr[idx]
    return out

class TSDataSampler:
    """
    Time-Series DataSampler for tabular data.
    """

    def __init__(
        self, data: pd.DataFrame, start, end, step_len: int, fillna_type: str = "none", dtype=np.float64, flt_data=None
    ):
        """
        Parameters
        ----------
        data : pd.DataFrame
            The raw tabular data with a MultiIndex (datetime, instrument).
        start :
            The indexable start time.
        end :
            The indexable end time.
        step_len : int
            The length of the time-series step.
        fillna_type : str
            How to handle missing data:
            - none: fill with np.nan
            - ffill: forward fill with previous samples
            - ffill+bfill: forward fill then backward fill
        dtype : type
            The data type to which the numpy array should be cast.
        flt_data : pd.Series
            A boolean Series to filter data.
        """
        self.start = start
        self.end = end
        self.step_len = step_len
        self.fillna_type = fillna_type

        # 确保双重索引排序
        assert data.index.names == ["datetime", "instrument"]
        self.data = data.sort_index()

        # 转为numpy数组，数据仓库
        self.data_arr = data.to_numpy(dtype=dtype)
        self.data_arr = np.append(
            self.data_arr, np.full((1, self.data_arr.shape[1]), np.nan, dtype=self.data_arr.dtype), axis=0
        )
        self.nan_idx = -1  # 数组末尾添加一行全nan，作为“占位符”

        # 构建时间代码 -> 数字索引；数字索引 -> 时间代码 映射（全局数字索引）
        self.idx_df, self.idx_map = self.build_index(self.data)

        ### 全局填充idx_arr，防止切片填充错误丢弃样本
        if self.fillna_type == "ffill":
            self.idx_df = self.idx_df.ffill()
        elif self.fillna_type == "ffill+bfill":
            self.idx_df = self.idx_df.ffill().bfill()
        else:
            assert self.fillna_type == "none"

        self.idx_arr = np.array(self.idx_df.values, dtype=np.float64) # idx_df numpy版
        self.idx_map = self.idx_map2arr(self.idx_map) # idx_map 字典 -> numpy array

        self.data_index = self.data.index

        if flt_data is not None: # 根据boolean pd.series 过滤数据，暂时没用
            self.flt_data = flt_data.reindex(self.data_index).fillna(False).astype(bool)
            self.idx_map = self.flt_idx_map(self.flt_data, self.idx_map)
            self.data_index = self.data_index[self.flt_data]

        # 根据参数起止时间切片数字索引
        self.start_idx, self.end_idx = self.data_index.slice_locs(
            start=pd.Timestamp(start), end=pd.Timestamp(end)
        ) # start_idx=12345， end_idx=56789

    @staticmethod
    def idx_map2arr(idx_map):
        dtype = np.int32
        no_existing_idx = (np.iinfo(dtype).max, np.iinfo(dtype).max) # 无效坐标(2147483647, 2147483647)

        max_idx = max(list(idx_map.keys())) # 全局数字索引最大值
        arr_map = []
        for i in range(max_idx + 1):
            arr_map.append(idx_map.get(i, no_existing_idx))
        arr_map = np.array(arr_map, dtype=dtype)
        return arr_map

    @staticmethod
    def flt_idx_map(flt_data, idx_map):
        idx = 0
        new_idx_map = {}
        for i, exist in enumerate(flt_data):
            if exist:
                new_idx_map[idx] = idx_map[i]
                idx += 1
        return new_idx_map

    def get_index(self):
        return self.data_index[self.start_idx: self.end_idx]

    @staticmethod
    def build_index(data: pd.DataFrame) -> tuple:
        idx_df = pd.Series(range(data.shape[0]), index=data.index, dtype=object).unstack()
        idx_df = idx_df.sort_index().sort_index(axis=1)

        idx_map = {}
        for i, (_, row) in enumerate(idx_df.iterrows()):
            for j, real_idx in enumerate(row):
                if not np.isnan(real_idx):
                    idx_map[real_idx] = (i, j)
        return idx_df, idx_map

    def _get_indices(self, row: int, col: int) -> np.array:
        # 根据idx_df中的行列向前追溯step_len天的行列对应的全局数字索引
        indices = self.idx_arr[max(row - self.step_len + 1, 0): row + 1, col]
        # 如果前面没有，用nan填充，后续丢弃
        if len(indices) < self.step_len:
            indices = np.concatenate([np.full((self.step_len - len(indices),), np.nan), indices])
        return indices
        '''
        # 切片时填充，弃用，替换为全局填充
        if self.fillna_type == "ffill":
            indices = np_ffill(indices)
        elif self.fillna_type == "ffill+bfill":
            indices = np_ffill(np_ffill(indices)[::-1])[::-1]
        else:
            assert self.fillna_type == "none"
        '''

    def _get_row_col(self, idx) -> tuple:
        if isinstance(idx, (int, np.integer)):
            real_idx = self.start_idx + idx # 将参数起止时间切片数字索引复原为全局数字索引
            if self.start_idx <= real_idx < self.end_idx:
                i, j = self.idx_map[real_idx] # 获取全局数字索引对应的idx_df中的行列
            else:
                raise KeyError(f"{real_idx} is out of bounds [{self.start_idx}, {self.end_idx})")
        elif isinstance(idx, tuple):
            date, inst = idx
            date = pd.Timestamp(date)
            i = bisect.bisect_right(self.idx_df.index, date) - 1
            j = bisect.bisect_left(self.idx_df.columns, inst)
        else:
            raise NotImplementedError(f"This type of input is not supported")
        return i, j

    def __getitem__(self, idx):
        if isinstance(idx, (list, np.ndarray)):
            indices = [self._get_indices(*self._get_row_col(i)) for i in idx] # 获取每只股票过去step_len天的全局数字索引数组
            indices = np.concatenate(indices)
        else:   
            indices = self._get_indices(*self._get_row_col(idx))

        indices = np.nan_to_num(indices.astype(np.float64), nan=self.nan_idx).astype(int) #全局数字索引数组中nan转为-1
        data = self.data_arr[indices] # 从数据仓库中提取数据array

        actual_indices = self.data_index[indices] # 数据对应的[时间, 代码]索引

        # 恢复三维的时序张量结构
        if isinstance(idx, (list, np.ndarray)):
            data = data.reshape(-1, self.step_len, *data.shape[1:])

        return data, actual_indices

    def __len__(self):
        return self.end_idx - self.start_idx


class TSDatasetH(Dataset):
    def __init__(self, data, step_len, **kwargs):
        self.step_len = step_len
        self.data = data
        self.sampler = TSDataSampler(data = data, step_len = step_len, **kwargs)

    def __getitem__(self, idx):
        return self.sampler[idx]

    def __len__(self):
        return len(self.sampler)

    def config(self, **kwargs):
        if "step_len" in kwargs:
            self.step_len = kwargs.pop("step_len")
        self.sampler.config(**kwargs)


class DateGroupedBatchSampler(Sampler):
    """
    按日期对数据索引进行分组的采样器。
    功能：
    1. __iter__: 作为一个迭代器，用于 DataLoader (全量遍历)。
    2. get_indices_by_date: 根据指定日期返回对应的索引列表 (增量查询)。
    """
    def __init__(self, data_source, shuffle=False):
        """
        Args:
            data_source: TSDatasetH 实例
            shuffle: 是否在迭代时打乱日期的顺序
        """
        self.data_source = data_source
        self.shuffle = shuffle
        # 获取当前 Dataset 涵盖的时间范围内的 multindex - subset_index (datetime, instrument) ---
        start_idx = self.data_source.sampler.start_idx
        end_idx = self.data_source.sampler.end_idx
        self.subset_index = self.data_source.sampler.data_index[start_idx:end_idx]
        
        # 核心：初始化时就构建 "日期 -> 索引列表" 的映射
        # self.date_to_indices_map: dict[pd.Timestamp, np.array]
        self.date_to_indices_map = self._build_date_map()
        
        # 缓存所有的 key (日期)，用于迭代
        self.all_dates = list(self.date_to_indices_map.keys())

    def _build_date_map(self):
        """
        构建 {日期: [相对索引列表]} 的映射字典
        """
        # 1. 提取时间索引
        datetimes = self.subset_index.get_level_values('datetime')
        
        # 2. 构造 Series，Values为日期
        # pd.Series(datetimes) 会生成默认的 RangeIndex (0, 1, 2...)
        # 这正好对应我们在 subset_index 中的相对位置
        dt_series = pd.Series(datetimes)
        
        # 3. 按日期值分组，并获取每组的索引 (indices)
        # indices 属性返回一个字典 {group_key: np.array([int_indices])}
        # 这里的 int_indices 就是我们要的整数索引
        return dt_series.groupby(dt_series).indices

    def __iter__(self):
        """
        迭代器接口：返回每一天的索引列表
        """
        dates_to_iter = self.all_dates.copy()
        
        if self.shuffle:
            np.random.shuffle(dates_to_iter)
        
        for date in dates_to_iter:
            # yield 一个 list 或 np.array
            yield self.date_to_indices_map[date]

    def __len__(self):
        return len(self.all_dates)

    def get_indices_by_date(self, target_date):
        """
        [关键新增] 获取指定日期的样本索引列表
        Args:
            target_date: str ('2023-01-01') 或 pd.Timestamp
        Returns:
            np.array: 该日期的索引列表。如果日期不存在，返回空数组。
        """
        ts = pd.Timestamp(target_date)
        return self.date_to_indices_map.get(ts, np.array([], dtype=int))
    

def custom_collate_fn(batch):
    data, indices = zip(*batch)  # Separate data and indexes
    data = torch.utils.data.dataloader.default_collate(data)  # Process data with the default collate function
    
    # Convert MultiIndex to List
    indices = [list(index) for index in indices]
    
    return data, indices


def init_data_loader(df, step_len, shuffle, start, end, num_workers, select_feature=None):
    """
    DataLoader Initialization Functions

    Parameters:
    - dataset: StockDataset 
    - shuffle: Whether to shuffle data

    Returns:
    - DataLoader 
    """
    if select_feature is not None:
        df = df[select_feature]

    dataset = TSDatasetH(df, step_len=step_len, start=start, end=end, fillna_type='ffill')
    sampler = DateGroupedBatchSampler(dataset, shuffle=shuffle)
    data_loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=custom_collate_fn,  
        pin_memory=False,
        num_workers=num_workers
    )
    return data_loader

if __name__ == "__main__":
    df = pd.read_pickle('data/csi_data.pkl')
    step_len = 1  # Time Series Length

    # Initializing the DataLoader
    data_loader = init_data_loader(df, step_len, 
                                   shuffle=False, start='2010-01-01', end='2015-01-01', 
                                   select_feature=None)

    # Iterating over data using DataLoader
    for batch, indices in data_loader:
        input_data, labels = batch[:,:,:-1], batch[:,-1,-1].unsqueeze(-1)
        
        # Index information is converted to a list
        # print("Batch Indices:", np.array(indices)[:, -1])
        print(input_data.shape, labels.shape)
    print("Done")