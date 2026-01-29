import os
from typing import List, Set, Dict
from collections import defaultdict
from config import settings, factor_registry, data_catalog
from config.factor_registry import AssetType, FactorDef, DataFrequency

class SqlBuilder:
    def __init__(self, context):
        self.registry = factor_registry.FACTOR_REGISTRY
        self.catalog = data_catalog.DATA_CATALOG
        self.context = context # SqlContext 实例

    def load_context(self, factors: List[str], start: str, end: str, asset_type: AssetType, target_category: str, force_daily: bool = False) -> str:
        """
        生成完整的 SQL 查询语句
        """
        # 1. 递归依赖解析
        needed_factors = self._resolve_dependencies(factors, target_category)
        
        # 2. 分类
        l1_cols = set()
        l2_cats = set()
        externals = [] # List[FactorDef with external]

        # 频率判定逻辑：仅由当前目标因子的频率决定
        # 如果 force_daily 为 True，强制为日频
        use_minute = False
        if not force_daily:
            for name in factors:
                if name in self.registry and self.registry[name].source_freq == DataFrequency.MINUTE:
                    use_minute = True
                    break

        for name in needed_factors:
            # Case A: 未注册 -> L1
            if name not in self.registry:
                l1_cols.add(name)
                continue
            
            f = self.registry[name]
            # 这里的 f.source_freq 不再改变 use_minute，因为跨 Category 的分钟因子在 L2 池里是日频的

            if f.external:
                # Case B: 外部引用
                externals.append(f)
            elif f.category != target_category:
                # Case C: 内部不同category引用
                l2_cats.add(f.category)
                # 内部因子也可能需要 L1 主键，但这里假设 L1 主表总会被 Select
        
        # 3. 读取L1始终包含主键
        id_col = settings.STOCK_COL if asset_type == AssetType.STOCK else settings.INDEX_COL
        l1_cols.add(settings.DATE_COL)
        l1_cols.add(id_col)
        if use_minute:
            l1_cols.add(settings.DATETIME_COL)

        # === SQL 构建 ===
        cte_parts = []
        
        # CTE 1: Base (L1 + Filter)
        current_table = self._build_base_cte(cte_parts, l1_cols, start, end, asset_type, use_minute)
        
        # CTE 2: Internal Joins (L2 Categories)
        if l2_cats:
            current_table = self._build_internal_joins(cte_parts, current_table, l2_cats, asset_type)

        # CTE 3: External Joins (Mappings & Benchmarks)
        if externals:
            current_table = self._build_external_joins(cte_parts, current_table, externals)

        # Final Select(此处排序！！！)
        final_sql = "WITH " + ",\n".join(cte_parts) + f" \nSELECT * FROM {current_table} ORDER BY {settings.DATE_COL}, {id_col}"

        return final_sql

    def _build_base_cte(self, cte_parts, l1_cols, start, end, asset_type, use_minute):
        cols_str = ", ".join(l1_cols)
        # 根据资产类型选择 L1 视图(已在_register_base_views中注册)
        if asset_type == AssetType.STOCK:
            base_view = "l1_stock_minute" if use_minute else "l1_stock"
        else:
            base_view = "l1_index"
        
        cte_parts.append(f"""
        base AS (
            SELECT {cols_str}
            FROM {base_view}
            WHERE {settings.DATE_COL} BETWEEN '{start}' AND '{end}'
        )""")
        return "base"
    
    def _build_internal_joins(self, cte_parts, prev_table, l2_cats, asset_type):
        id_col = settings.STOCK_COL if asset_type == AssetType.STOCK else settings.INDEX_COL

        # 确定根目录
        pool_dir = settings.L2_FEATURE_POOL if asset_type == AssetType.STOCK else settings.L2_INDEX_POOL

        for cat in l2_cats:
            cte_name = f"join_{cat}"
            # 拼接物理路径
            cat_path = os.path.join(pool_dir, f"category={cat}", "**/*.parquet")
            
            cte_parts.append(f"""
            {cte_name} AS (
                SELECT 
                    prev.*, 
                    feat.* EXCLUDE ({settings.DATE_COL}, {id_col}, category)
                FROM {prev_table} prev
                LEFT JOIN read_parquet('{cat_path}', hive_partitioning=true) feat 
                ON prev.{settings.DATE_COL} = feat.{settings.DATE_COL} 
                   AND prev.{id_col} = feat.{id_col}
            )""")
            # 注意：不再需要 WHERE feat.category = '{cat}'，因为物理隔离了
            
            prev_table = cte_name

        return prev_table
    
    def _build_external_joins(self, cte_parts, prev_table, externals):
        # 这里的 externals 是 FactorDef 对象列表
        # 我们按 binding_key (数据源) 分组，优化 Join 次数
        groups = defaultdict(list)
        for f in externals:
            groups[f.external.table_name].append(f)

        # 排序：Mapping 优先，Benchmark 次之，Index Table 最后
        # 这样保证了“先挂载行业代码，再 Join 行业指数”的依赖顺序
        def sort_key(item):
            t_name = item[0]
            cat_type = self.catalog[t_name]["type"]
            if cat_type == "event_map": return 0
            if cat_type == "benchmark": return 1
            return 2 # index_table 依赖 map，必须最后
            
        sorted_items = sorted(groups.items(), key=sort_key)
            
        for table_name, factors in sorted_items:
            cat_cfg = self.catalog[table_name]
            
            # 第二层分组: 物理 Category (决定文件路径)
            # 对于 Mapping 表 (Event)，通常没有 Category 概念，直接用 Catalog 里的 Path
            # 对于 Index/Benchmark，通常存在于 L2_INDEX_POOL，需要按 Category 读取
            phys_groups = defaultdict(list)
            
            if cat_cfg["type"] == "event_map":
                # Mapping 类型直接用 Catalog 路径，不分 Category
                phys_groups["__RAW__"] = factors
            else:
                # Index/Benchmark 类型，根据因子定义的 category 分组
                for f in factors:
                    phys_groups[f.category].append(f)

            # 遍历物理分组生成 CTE
            for phys_cat, sub_factors in phys_groups.items():
                # --- A. 确定视图名和路径 ---
                view_name = f"view_ext_{table_name}_{phys_cat}"
                
                if phys_cat == "__RAW__":
                    # 原始文件 (Mapping)，路径在 Catalog 里
                    path = cat_cfg["path"]
                else:
                    # 指数特征，路径动态拼接: L2_INDEX_POOL / category={phys_cat}
                    path = os.path.join(settings.L2_INDEX_POOL, f"category={phys_cat}/", "**/*.parquet")

                # 注册视图 (传递 is_hive 参数)
                self.context.register_external_view(
                    view_name, 
                    path, 
                    filter_clause=cat_cfg.get("filter"),
                    is_hive=cat_cfg.get("is_hive", True) 
                )

                # --- B. 构造 Select (Rename) ---
                select_list = ["t1.*"]
                for f in sub_factors:
                    phys_col = f.external.col_name
                    alias = f.name
                    
                    if cat_cfg["type"] == "event_map":
                        time_out = cat_cfg.get("time_col_out", "out_date")
                        expr = f"""
                        CASE 
                            WHEN t2.{time_out} IS NULL OR t1.{settings.DATE_COL} <= t2.{time_out}
                            THEN t2.{phys_col}
                            ELSE NULL 
                        END AS {alias}
                        """
                        select_list.append(expr)
                    else:
                        select_list.append(f"t2.{phys_col} AS {alias}")

                # --- C. 构造 Join ---
                join_clause = ""
                if cat_cfg["type"] == "event_map":
                    keys = cat_cfg["join_keys"]
                    time_in = cat_cfg.get("time_col_in", "in_date")
                    on_parts = [f"t1.{k} = t2.{k}" for k in keys]
                    on_parts.append(f"t1.{settings.DATE_COL} >= t2.{time_in}")
                    join_clause = f"ASOF LEFT JOIN {view_name} t2 ON {' AND '.join(on_parts)}"
                    
                elif cat_cfg["type"] == "benchmark":
                    # Broadcast Join
                    join_clause = f"LEFT JOIN {view_name} t2 ON t1.{settings.DATE_COL} = t2.{settings.DATE_COL}"
                    
                elif cat_cfg["type"] == "index_table":
                    # Mapping Join
                    left_key = sub_factors[0].external.join_on_field
                    right_key = settings.INDEX_COL
                    join_clause = f"LEFT JOIN {view_name} t2 ON t1.{settings.DATE_COL} = t2.{settings.DATE_COL} AND t1.{left_key} = t2.{right_key}"

                # --- D. 生成 CTE ---
                cte_name = f"join_ext_{table_name}_{phys_cat}"

                cte_parts.append(f"""
                {cte_name} AS (
                    SELECT {', '.join(select_list)}
                    FROM {prev_table} t1
                    {join_clause}
                )""")
                
                prev_table = cte_name
            
        return prev_table

    def _resolve_dependencies(self, factors, target_cat):
        # 逻辑同之前的 SmartLoader，只是遇到 External 就不递归了
        visited = set()
        stack = list(factors)
        needed = set()
        
        while stack:
            name = stack.pop()
            if name in visited: continue
            visited.add(name)
            
            if name not in self.registry:
                needed.add(name)
                continue
                
            f = self.registry[name]
            
            # External 视为叶子节点 (成品)
            if f.external:
                needed.add(name)
                # 如果有依赖 (如依赖 industry_code)，继续递归
                if f.deps: stack.extend(f.deps)
                continue
            
            # 同资产内部因子
            if f.category == target_cat:
                # 中间变量 -> 继续递归
                if f.deps: stack.extend(f.deps)
            else:
                # 其他 Category -> 成品输入
                needed.add(name)
                
        return needed