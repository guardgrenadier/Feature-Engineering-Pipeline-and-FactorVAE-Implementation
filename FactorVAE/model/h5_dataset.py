import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Sampler
import numpy as np
import h5py
import random
import os


class H5CrossSectionDataset(Dataset):
    """
    一个高效的PyTorch Dataset，用于读取预处理的HDF5文件。
    HDF5 文件的结构应为：
    - key: 'YYYY-MM-DD' (日期字符串)
    - value: (N_stocks, seq_len, features + labels) 的 NumPy 数组
    """
    def __init__(self, h5_path):
        self.h5_path = h5_path
        self._file = None  # HDF5 文件句柄将由 worker 懒加载
        
        if not os.path.exists(h5_path):
            raise FileNotFoundError(f"HDF5 文件未找到: {h5_path}。请先运行 preprocess.py。")
            
        # 在 __init__ 中一次性读取所有 keys
        # 这很快，并且避免了在 __getitem__ 中访问文件
        try:
            with h5py.File(self.h5_path, 'r') as f:
                self.date_keys = sorted(list(f.keys())) # 确保有序

        except Exception as e:
            print(f"错误: 无法读取HDF5文件 {self.h5_path}。")
            raise e
            
        if not self.date_keys:
            print(f"警告: HDF5 文件 {h5_path} 为空或不包含任何日期键。")

    @property
    def file(self):
        """
        为每个 Dataloader worker 懒加载 HDF5 文件句柄。
        这对于多进程 (num_workers > 0)至关重要。
        """
        if self._file is None:
            self._file = h5py.File(self.h5_path, 'r')
        return self._file

    def __len__(self):
        # 数据集的总长度是总截面数（总天数）
        return len(self.date_keys)

    def __getitem__(self, idx):
        """
        根据 Sampler 提供的索引 (idx)，返回一个完整的截面数据。
        """
        # 根据索引获取日期 key
        date_key = self.date_keys[idx]

        # 1. 关键：读取 HDF5 Group ---
        data_np_all = self.file[f"{date_key}/data"][()]
        instruments_np = self.file[f"{date_key}/instruments"][()]
        
        # 2. 直接转换为 Tensor，不再进行标签切片
        # 后续在 train/test 循环中根据 num_features 进行切分
        return torch.from_numpy(data_np_all.astype(np.float32)), date_key, instruments_np  # 类型为float32，节约内存


class EpochSampler(Sampler):
    """
    一个 Sampler，用于从整个数据集中随机抽取 'num_days_per_epoch' 个截面。
    这完全符合您“随机从整理后的数据里抽取100个batch”的设想。
    """
    def __init__(self, data_source, num_days_per_epoch, shuffle=True):
        self.data_source = data_source
        self.shuffle = shuffle
        
        # 数据源的总天数 
        self.total_indices = list(range(len(data_source)))
        
        # 确保 num_days_per_epoch 不超过总天数
        self.num_days_per_epoch = min(num_days_per_epoch, len(self.total_indices))
        if num_days_per_epoch > len(self.total_indices):
             print(f"警告: num_days_per_epoch ({num_days_per_epoch}) 大于可用总天数 ({len(self.total_indices)}). "
                   f"将使用 {len(self.total_indices)}。")

    def __iter__(self):
        indices_to_use = self.total_indices.copy()
        
        if self.shuffle:
            random.shuffle(indices_to_use)
        
        # 截取指定数量的 "天" 作为这个 epoch 的批次
        selected_indices = indices_to_use[:self.num_days_per_epoch]
        
        # 返回这些 "天" 的索引
        return iter(selected_indices)

    def __len__(self):
        # Dataloader 的长度 (len(dataloader)) 将是这个值
        return self.num_days_per_epoch


def pass_through_collate(batch):
    """
    一个特殊的 collate_fn。
    因为我们的 Dataset 的 __getitem__ 已经返回了 *一整个* batch (一天的截面)
    所以 DataLoader (设置 batch_size=1) 会返回一个 list: [ (N_stocks, seq, feat) ]
    这个函数只是简单地把那个唯一的元素取出来。
    """
    if not isinstance(batch, list) or len(batch) != 1:
        # 除非是最后一个batch且drop_last=False，但我们的sampler没有drop_last
        if len(batch) == 0:
            return None # 处理空 batch
        raise ValueError(f"Collate function 期望 batch_size=1。实际收到: {len(batch)}")
    
    # batch[0] 是 __getitem__ 的完整返回: (tensor, date_key, instruments_np)
    data, date, instruments = batch[0]
    
    # 将标识符打包成一个元组返回
    identifiers = (date, instruments)
    
    return data, identifiers # <--- 返回 (data_tensor, (date, instruments))


def init_h5_dataloader(h5_path, shuffle, num_workers, num_days_per_epoch):
    """
    初始化 DataLoader 的函数。
    """
    # 1. 创建 H5 Dataset
    dataset = H5CrossSectionDataset(h5_path)
    
    if len(dataset) == 0:
        print(f"错误：HDF5数据集 {h5_path} 为空。")
        return None # 返回 None 以便在 main.py 中处理

    # 2. 创建 Epoch Sampler
    sampler = EpochSampler(dataset, num_days_per_epoch, shuffle)
    
    # 3. 创建 DataLoader
    data_loader = DataLoader(
        dataset,
        sampler=sampler,
        batch_size=1,  # 关键：batch_size 必须为 1
                       # 因为 __getitem__ 返回的就是一个完整的 batch
        collate_fn=pass_through_collate, # 关键：使用自定义 collate
        pin_memory=False,
        num_workers=num_workers,
        persistent_workers=True if num_workers > 0 else False
    )
    
    return data_loader