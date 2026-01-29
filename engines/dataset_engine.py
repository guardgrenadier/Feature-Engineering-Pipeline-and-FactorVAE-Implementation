import os
import polars as pl
import polars.selectors as cs
from datetime import date
from engines.compiler import FactorCompiler
from engines.context import CompilationContext
from config import settings, factor_registry
from config.factor_registry import AssetType
from engines.sql_context import SqlContext
from engines.sql_builder import SqlBuilder
from operators import process_operators

class FeatureProcessor:
    """
    负责将 L2 Raw Features 处理为 L3 Model-Ready Features (Parquet)
    - 针对特定模型配置进行处理
    - 支持每个特征独立的 Pipeline 定义
    - 自动生成嵌套表达式并进行编译
    - 结果保存在 L3 级目录下的模型子目录中
    """
    def __init__(self, model_config):
        """
        Args:
            model_config: 模型配置文件模块 (如 FactorVAE.model_config)
        """
        self.model_config = model_config
        # 加接数据集配置 (假设 dataset_config 在同一目录下或通过 model_config 引用)
        import importlib
        try:
            # 优先从 model_config 所在的包加载 dataset_config
            pkg_name = model_config.__name__.rsplit('.', 1)[0]
            self.dataset_config = importlib.import_module(f"{pkg_name}.dataset_config")
        except (ImportError, AttributeError):
            # 兼容性方案
            self.dataset_config = model_config
            
        self.context = SqlContext()
        self.builder = SqlBuilder(self.context)
        
    def run_pipeline(self, start_year: int, end_year: int):
        """执行全量/增量处理"""
        
        # 1. 确定要负载的原始数据列
        feature_config = self.dataset_config.FEATURE_CONFIG
        label_list = self.dataset_config.LABEL_LIST
        aux_cols = getattr(self.dataset_config, "AUX_COLS", [])
        
        # 解析 FEATURE_CONFIG 中的所有原始依赖
        raw_deps = set()
        from engines.parser import extract_variables
        from operators.base import OPERATOR_REGISTRY
        
        for target_name, steps in feature_config.items():
            if not steps:
                raw_deps.add(target_name)
            else:
                # 构造并解析生成的表达式 strings
                expr_str = self._build_expr_string(steps)
                vars_found = extract_variables(expr_str)
                for v in vars_found:
                    if v not in OPERATOR_REGISTRY: raw_deps.add(v)
        
        # 合并所有需要的原始列 (Features + Labels + Aux)
        all_raw_cols = list(set(list(raw_deps) + label_list + aux_cols))
        
        # 2. 确定输出目录 (包含版本号)
        model_name = getattr(self.model_config, "MODEL_NAME", "UnknownModel")
        out_root = os.path.join(settings.L3_PROCESSED_FEAT, model_name)
        os.makedirs(out_root, exist_ok=True)
        
        # 3. 按年循环处理
        for year in range(start_year, end_year + 1):
            start_date = f"{year}-01-01"
            end_date = f"{year}-12-31"
            
            print(f"\n>>> [Processor] Processing L3 Features for {year} (Model: {model_name}, Version: {self.dataset_config.DATASET_VERSION})...")
            
            # --- A. Load Raw Data (L2) ---
            sql = self.builder.load_context(
                all_raw_cols, 
                start_date, 
                end_date, 
                AssetType.STOCK, 
                target_category="mix",
                force_daily=True
            )
            
            lf = self.context.execute_to_lazy(sql, settings.STOCK_COL)
            
            # --- B. Execute Pipeline ---
            lf_processed = self._apply_pipeline(lf, feature_config)
            
            # --- C. Slice & Format ---
            target_features = list(feature_config.keys())
            keep_cols = [settings.DATE_COL, settings.STOCK_COL] + target_features + label_list
            
            lf_final = (
                lf_processed.select(keep_cols)
                .select(
                    pl.col(settings.STOCK_COL).cast(pl.String),
                    pl.col(settings.DATE_COL),
                    cs.float().cast(settings.FLOAT_TYPE),
                    cs.integer().cast(settings.FLOAT_TYPE)
                )
                .sort([settings.DATE_COL, settings.STOCK_COL])
            )
            
            # --- D. Write to Parquet (L3) ---
            lf_final.collect().write_parquet(
                out_root,
                partition_by=[settings.DATE_COL],
                compression="zstd"
            )
            print(f"    Written to {out_root}")

    def _apply_pipeline(self, lf: pl.LazyFrame, feature_config: dict) -> pl.LazyFrame:
        """应用每特征独立的处理流"""
        compiler = FactorCompiler()
        
        # 这里我们不在循环内 flush，而是让 compiler 积累所有特征的阶段
        # 提高并行度
        for target_name, steps in feature_config.items():
            expr_str = self._build_expr_string(steps)
            print(f"    Compiling {target_name}: {expr_str}")
            compiler.compile(target_name, expr_str)
            
        return compiler.flush(lf)

    def _build_expr_string(self, steps: list) -> str:
        """将步骤列表组装成嵌套 DSL 字符串"""
        if not steps:
            return "" # 应当在调用处处理
            
        if len(steps) == 1:
            return steps[0]
            
        expr_str = steps[0]
        for op in steps[1:]:
            if "(" in op:
                parts = op.split("(", 1)
                func_name = parts[0]
                args_part = parts[1].strip()
                if args_part.startswith(")"):
                    # 情况: "cs_zscore()" -> "cs_zscore(expr)"
                    expr_str = f"{func_name}({expr_str})"
                else:
                    # 情况: "mad(k=5.0)" -> "mad(expr, k=5.0)"
                    expr_str = f"{func_name}({expr_str}, {args_part}"
            else:
                # 情况: "neutralize" -> "neutralize(expr)"
                expr_str = f"{op}({expr_str})"
        return expr_str
