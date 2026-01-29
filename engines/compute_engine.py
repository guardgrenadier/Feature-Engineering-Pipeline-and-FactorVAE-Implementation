import polars as pl
import polars.selectors as cs
import os
from datetime import date, timedelta
from engines.sql_context import SqlContext
from engines.sql_builder import SqlBuilder
from engines.compiler import FactorCompiler
from engines.context import CompilationContext
from config import settings, factor_registry
from config.factor_registry import AssetType, DataFrequency
from operators.base import set_global_group_key

class ComputeEngine:
    def __init__(self):
        self.context = SqlContext()
        self.builder = SqlBuilder(self.context)
        self.compiler = FactorCompiler()
        
    def run_category(
        self, 
        category: str, 
        start_year: int, 
        end_year: int, 
        asset_type: AssetType = AssetType.STOCK,
        chunking: bool=True
    ):
        """
        按 Category 执行全量/增量计算
        """
        # 1. 筛选目标因子
        target_factors = [
            f for f in factor_registry.FACTOR_REGISTRY.values()
            if f.category == category 
            and f.asset_type == asset_type
            and f.external is None # 仅计算有计算逻辑的因子，排除外部引用 (Alias)
        ]
        
        if not target_factors:
            print(f"Category '{category}' (Asset: {asset_type.value}) is empty.")
            return

        # 2. 策略配置
        id_col = settings.STOCK_COL if asset_type == AssetType.STOCK else settings.INDEX_COL # 配置代码列
        set_global_group_key(id_col) # 设置算子分组键
        is_minute = any(f.source_freq == DataFrequency.MINUTE for f in target_factors) # 是否分钟数据
        use_chunking = True if is_minute else chunking
        buffer_days = 20 if is_minute else 90 # 缓冲长度
        
        base_pool = settings.L2_FEATURE_POOL if asset_type == AssetType.STOCK else settings.L2_INDEX_POOL # 输出池
        out_dir = os.path.join(base_pool, f"category={category}")

        # 3. --- 定义时间循环范围 ---
        if use_chunking:  # 按年生成时间段
            time_ranges = [
                (date(y, 1, 1), date(y, 12, 31)) 
                for y in range(start_year, end_year + 1)
            ]
        else:  # 全量作为一个时间段
            time_ranges = [
                (date(start_year, 1, 1), date(end_year, 12, 31))
            ]

        #  按年循环
        for target_start, target_end in time_ranges:
            print(f"\n>>> Processing {target_start} to {target_end} | Cat: {category} | Asset: {asset_type.value} ...")
            # 年初-buffer
            load_start = target_start - timedelta(days=buffer_days)
            
            # A. Load Context (传入 target_category 以阻断递归)
            # 1. 生成 SQL
            target_names = [f.name for f in target_factors] # 仅names，List[str]
            sql = self.builder.load_context(
                target_names, 
                str(load_start), 
                str(target_end),
                asset_type,
                category
            )
            
            # 2. 执行 SQL -> LazyFrame
            print(f"Generating SQL and Context...")
            lf = self.context.execute_to_lazy(sql, id_col)

            if is_minute:
                # 假设分钟线表里有 'datetime' 列
                lf = lf.sort([settings.DATE_COL, id_col, settings.DATETIME_COL])
            
            # B. Execute Calculation
            lf = self._execute_calculation(lf, target_factors)
            
            # C. Slice & Select
            # 仅保留：日期、ID、目标因子列
            # 排除：Buffer数据、中间变量、以及 Mapping 挂载上来的行业代码列 (除非它本身就在 target_factors 里)
            cols_to_write = [settings.DATE_COL, id_col] + target_names
            
            lf_final = (
                lf.filter(pl.col(settings.DATE_COL) >= target_start)
            )

            # [关键] 分钟数据聚合为日频
            if is_minute:
                # 既然是日频因子库，分钟数据计算完后必须压缩回日频 (1 row per stock per day)
                # 此时因子列 (如 cret) 的值在日内所有 bar 上应该是相同的 (通过 intraday_* 算子保证)
                # 我们只需取每组的第一行即可
                print(f"Aggregating minute data to daily...")
                lf_final = lf_final.group_by([settings.DATE_COL, id_col]).agg(pl.all().first())

            lf_final = (
                lf_final.select(cols_to_write)
                  .select(
                      pl.col(id_col).cast(pl.String), # 存为 String 兼容性好
                      pl.col(settings.DATE_COL),
                      cs.float().cast(settings.FLOAT_TYPE),    # 强制 Float32
                      cs.integer()                    # 保持 Int
                  )
            )
            
            # D. Write
            # 必须排序
            df = lf_final.sort([settings.DATE_COL, id_col]).collect()
            
            if df.height > 0:
                df.write_parquet(
                    out_dir,
                    partition_by=[settings.DATE_COL],
                    compression="zstd"
                )
                print(f"    Written {df.height} rows to {out_dir}")
            else:
                print("    No data produced.")
            # 释放内存
            del df
            import gc
            gc.collect()

    def _execute_calculation(self, lf: pl.LazyFrame, factors: list) -> pl.LazyFrame:
        current_lf = lf
        
        # 1. 重置编译器 (Scope: 本批次)
        self.compiler.reset()
        
        for f in factors:
            # --- 分支 A: 字符串 DSL ---
            if isinstance(f.expr, str):
                # 编译 -> 写入 compiler.stages
                self.compiler.compile(f.name, f.expr)

            # --- 分支 B: Python 函数 ---
            elif callable(f.expr):
                # 使用上下文管理器 -> 自动处理拦截开关
                with CompilationContext.use(self.compiler):
                    try:
                        kwargs = {d: pl.col(d) for d in f.deps}
                        # 执行函数 -> 触发装饰器 -> 写入 compiler.stages
                        final_expr = f.expr(**kwargs)
                        # 将最终结果也作为一个 stage 加入
                        self.compiler.stages.append({f.name: final_expr})
                    except Exception as e:
                        print(f"Error computing {f.name}: {e}")
                        raise e
            
            # 增量应用 Stages
            # 无论上述哪个分支产生了新 stage，都在这里统一应用并从编译器“冲刷”到 LazyFrame 中
            current_lf = self.compiler.flush(current_lf)
                
        return current_lf