# engines/expression_engine.py
import polars as pl
from engines.operators import OPERATOR_MAP  # <--- 导入统一的 OPERATOR_MAP
import glob
import os
from datetime import datetime

def parse_expression_to_polars(expression: str) -> pl.Expr:
    """
    递归解析因子表达式字符串，并返回一个Polars表达式。
    (此函数的解析逻辑与您 中的完全相同)
    """
    expression = expression.strip()

    # 基础情况: 列名或数字
    if expression.lower() == 'none':
        return None

    if '(' not in expression:
        try:
            return int(expression)
        except ValueError:
            try:
                return float(expression)
            except ValueError:
                return pl.col(expression)

    # 递归情况: 函数调用
    if '(' in expression and expression.endswith(')'):
        func_name = expression[:expression.index('(')]
        args_str = expression[expression.index('(') + 1: -1]

        # 智能解析参数 (处理嵌套函数)
        args = []
        bracket_count = 0
        current_arg = []
        for char in args_str:
            if char == ',' and bracket_count == 0:
                args.append(''.join(current_arg).strip())
                current_arg = []
            else:
                current_arg.append(char)
                if char == '(': bracket_count += 1
                elif char == ')': bracket_count -= 1
        if current_arg:
            args.append(''.join(current_arg).strip())

        # 递归地将参数字符串解析为Polars表达式
        computed_args = [parse_expression_to_polars(arg) for arg in args]

        # 调用对应的算子函数
        if func_name in OPERATOR_MAP:
            return OPERATOR_MAP[func_name](*computed_args)
        else:
            raise ValueError(f"Unknown function in expression: {func_name}")

    raise ValueError(f"Invalid expression format: {expression}")


def get_dates_to_process(force_full_run: bool, source_dir: str, target_dir: str = None) -> list:
    """
    核心逻辑：比较源目录(L1)和目标目录(L3)，找出需要处理的日期列表。
    """
    # 1. 发现源目录 (L1) 的所有日期
    # 我们以 L1 Daily 为基准，因为它定义了有哪些交易日
    l1_partitions = glob.glob(os.path.join(source_dir, 'dt=*'))
    if not l1_partitions:
        print(f"错误：在源目录 {source_dir} 中没有找到 'dt=' 分区。")
        return [], []
    
    # 提取日期字符串 (例如 "2023-01-01")
    l1_dates = {os.path.basename(p).split('=')[-1] for p in l1_partitions}
    
    if force_full_run:
        print("模式: 全量重建 (Force Full Run)")
        dates_to_process = sorted(list(l1_dates))
        dates_to_process_date = [datetime.strptime(d, '%Y-%m-%d').date() for d in dates_to_process]
        return dates_to_process, dates_to_process_date
    
    # 2. 发现目标目录 (L3) 已有的日期
    if not os.path.exists(target_dir):
        l3_dates = set()
    else:
        l3_partitions = glob.glob(os.path.join(target_dir, 'dt=*'))
        l3_dates = {os.path.basename(p).split('=')[-1] for p in l3_partitions}
    
    # 3. 计算差集 (L1有 但 L3没有 的日期)
    dates_to_process = sorted(list(l1_dates - l3_dates))
    
    if not dates_to_process:
        print("无需更新：L3 股票特征库已是最新。")
        return [], []
        
    print(f"发现 {len(dates_to_process)} 个新日期需要处理。")
    
    dates_to_process_date = [datetime.strptime(d, '%Y-%m-%d').date() for d in dates_to_process]
    
    return dates_to_process, dates_to_process_date

def build_citic_level_info(citic_member_path: str):
    """
    返回一个字典，键如“citicl1index”，值是中信一二三级行业指数的unique的list
    """
    try:
        df_member_events = pl.read_parquet(citic_member_path)
    except Exception as e:
        print(f"错误: 无法读取行业成分股文件。 {e}")
        return
    
    df_member_level = df_member_events.select(
        pl.col('l1_code'),
        pl.col('l2_code'),
        pl.col('l3_code')
    ).drop_nulls()

    citic_index = {}

    for level in df_member_level.columns:
        indexs = df_member_level.get_column(level).unique().to_list()
        citic_index[f'{level[:2]}'] = indexs

    return citic_index
