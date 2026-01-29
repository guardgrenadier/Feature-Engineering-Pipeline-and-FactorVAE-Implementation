import polars as pl
import polars.selectors as cs
import os
from typing import List, Set, Dict, Tuple
from collections import defaultdict
from config import settings, factor_registry, data_catalog
from config.factor_registry import AssetType, JoinType, DataFrequency
from utils.logger import logger

class SmartLoader:
    def __init__(self):
        self.registry = factor_registry.FACTOR_REGISTRY
        self.catalog = data_catalog.DATA_CATALOG

    def load_context(
        self, 
        factors: List[str], 
        start_date: str, 
        end_date: str, 
        asset_type: AssetType,
        target_category: str
    ) -> pl.LazyFrame:
        """
        加载上下文数据 (L1 + L2 + Mappings + Externals)
        """
        # 1. 递归解析依赖 (带边界)
        all_needed_vars = self._resolve_recursive_dependencies(factors, asset_type, target_category)
        
        # 2. 变量分类
        l1_cols = set()
        l2_internal_categories = defaultdict(list)
        l2_external_aliases = [] 
        mapping_factors = []     
        
        has_minute_dependency = False

        for var in all_needed_vars:
            # Case A: 未注册 -> L1
            if var not in self.registry:
                l1_cols.add(var)
                continue
            
            def_obj = self.registry[var]
            
            if def_obj.source_freq == DataFrequency.MINUTE:
                has_minute_dependency = True
            
            # Case B: Mapping 因子
            if def_obj.category == 'mapping':
                mapping_factors.append(def_obj)
                continue

            # Case C: Alias (外部引用)
            if def_obj.category == 'alias':
                l2_external_aliases.append(var) # 存名字
                continue
            
            # Case D: 内部因子 (跨Category引用)
            # 注意：同 Category 的因子在递归阶段已经被拆解为 L1/Alias 了，不会出现在这里
            cat = def_obj.category
            l2_internal_categories[cat].append(var)

        logger.info(f"Load Plan | Target: {target_category} | "
                    f"L1: {len(l1_cols)} | "
                    f"L2 Internal: {list(l2_internal_categories.keys())} | "
                    f"Mappings: {len(mapping_factors)} | "
                    f"Externals: {len(l2_external_aliases)}")

        # ---------------------------------------------------------------------
        # Step 3: 加载 L1 主表 (Backbone)
        # ---------------------------------------------------------------------
        id_col = settings.STOCK_COL if asset_type == AssetType.STOCK else settings.INDEX_COL
        
        if asset_type == AssetType.STOCK:
            path = settings.L1_STOCK_MINUTE if has_minute_dependency else settings.L1_STOCK_DAILY
        else:
            path = settings.L1_INDEX_DAILY

        q_main = self._scan_with_type_enforcement(path, id_col)
        
        # 谓词下推
        q_main = q_main.filter(
            pl.col(settings.DATE_COL).is_between(
                pl.lit(start_date).str.to_date(), 
                pl.lit(end_date).str.to_date()
            )
        )
        # 投影下推
        needed_l1 = list(l1_cols | {settings.DATE_COL, id_col})
        q_main = q_main.select(needed_l1)
        
        # ---------------------------------------------------------------------
        # Step 4: 挂载行业映射 (Mappings)
        # ---------------------------------------------------------------------
        if mapping_factors:
            q_main = self._load_mappings(q_main, mapping_factors)
        
        # ---------------------------------------------------------------------
        # Step 5: 关联 L2 内部特征 (Internal Join)
        # ---------------------------------------------------------------------
        pool_dir = settings.L2_FEATURE_POOL if asset_type == AssetType.STOCK else settings.L2_INDEX_POOL
        
        for category, feat_list in l2_internal_categories.items():
            cat_path = os.path.join(pool_dir, f"category={category}")
            try:
                q_cat = self._scan_with_type_enforcement(cat_path, id_col)
                q_cat = q_cat.filter(
                    pl.col(settings.DATE_COL).is_between(
                        pl.lit(start_date).str.to_date(), 
                        pl.lit(end_date).str.to_date()
                    )
                )
                sel_cols = list(set(feat_list) | {settings.DATE_COL, id_col})
                q_cat = q_cat.select(sel_cols)
                
                q_main = q_main.join(
                    q_cat, on=[settings.DATE_COL, id_col], how="left", coalesce=True
                )
            except Exception:
                pass # 忽略缺失的 Category

        # ---------------------------------------------------------------------
        # Step 6: 关联 L2 外部特征 (External Join)
        # ---------------------------------------------------------------------
        if l2_external_aliases:
            q_main = self._join_externals(q_main, l2_external_aliases, start_date, end_date)
        
        return q_main

    def _resolve_recursive_dependencies(self, factors: List[str], asset_type: AssetType, target_category: str) -> Set[str]:
        """递归解析依赖"""
        visited = set()
        stack = list(factors)
        needed = set()

        # 对立类型 (Stock <-> Index)
        opposite_type = AssetType.INDEX if asset_type == AssetType.STOCK else AssetType.STOCK

        while stack:
            name = stack.pop()
            if name in visited: continue
            visited.add(name)

            if name not in self.registry:
                needed.add(name) # L1
                continue
            
            def_obj = self.registry[name]
            
            # 1. Alias/Mapping: 视为叶子节点 (成品)
            if def_obj.category in ['alias', 'mapping']:
                needed.add(name)
                # 重要：如果 Alias 有显式依赖 (如 mapping key)，也要加入栈
                if def_obj.deps:
                    for dep in def_obj.deps:
                        stack.append(dep)
                continue
            
            # 2. 跨资产类型: 视为外部依赖 (成品)
            if def_obj.asset_type != asset_type:
                # 只有 Stock -> Index 允许，反之通常禁止 (除非特殊设计)
                if asset_type == AssetType.STOCK and def_obj.asset_type == AssetType.INDEX:
                    needed.add(name)
                else:
                    needed.add(name) # Fallback
                continue

            # 3. 同资产类型
            if def_obj.category == target_category:
                # 中间变量 -> 继续递归
                if def_obj.deps:
                    for dep in def_obj.deps:
                        stack.append(dep)
            else:
                # 其他 Category -> 成品输入
                needed.add(name)
                
        return needed

    def _load_mappings(self, q_main: pl.LazyFrame, mapping_defs: List[object]) -> pl.LazyFrame:
        """批量挂载行业映射"""
        grouped_defs = defaultdict(list)
        for f in mapping_defs:
            grouped_defs[f.binding_key].append(f)
            
        for bind_key, defs in grouped_defs.items():
            if bind_key not in self.catalog: continue
            map_config = self.catalog[bind_key]
            
            # 1. 扫描文件
            q_map = pl.scan_parquet(map_config["path"])
            
            # 2. 准备 Projection
            stock_col = map_config.get("stock_col", "stock_code")
            date_cols = map_config.get("date_cols", ["in_date", "out_date"])
            
            base_cols = [
                pl.col(stock_col).alias(settings.STOCK_COL).cast(settings.CAT_TYPE),
                pl.col(date_cols[0]).alias("in_date"),
                pl.col(date_cols[1]).alias("out_date")
            ]
            
            target_cols = []
            rename_map = {}
            validity_exprs = []
            FUTURE_DATE = pl.date(2099, 12, 31)

            for f in defs:
                # 确定物理列名：优先用 Catalog 的 target_col，否则用 Factor 的 source_name
                phys_col = map_config.get("target_col", f.source_name)
                if not phys_col: phys_col = f.name # Fallback
                
                # 如果这个列还没选过，选它
                if phys_col not in rename_map:
                    target_cols.append(pl.col(phys_col))
                    rename_map[phys_col] = []
                rename_map[phys_col].append(f.name)
                
                # 构建有效期校验表达式
                expr = (
                    pl.when(pl.col(settings.DATE_COL) <= pl.col("out_date").fill_null(FUTURE_DATE))
                    .then(pl.col(f.name)) # 注意：这里引用的是 rename 后的名字
                    .otherwise(None)
                    .alias(f.name)
                )
                validity_exprs.append(expr)

            # 3. 读取 & Rename
            q_map = q_map.select(base_cols + target_cols)
            # 处理一对多 rename (同一物理列给多个因子)
            with_col_exprs = []
            for phys, aliases in rename_map.items():
                for alias in aliases:
                    with_col_exprs.append(pl.col(phys).alias(alias))
            q_map = q_map.with_columns(with_col_exprs)

            # 4. Join AsOf
            q_map = q_map.sort("in_date").set_sorted("in_date")
            q_main = q_main.sort(settings.DATE_COL).set_sorted(settings.DATE_COL)
            
            q_main = q_main.join_asof(
                q_map,
                left_on=settings.DATE_COL,
                right_on="in_date",
                by=settings.STOCK_COL,
                strategy="backward"
            )
            
            # 5. Apply Validity & Clean
            q_main = q_main.with_columns(validity_exprs).drop(["in_date", "out_date"])

        return q_main

    def _join_externals(self, q_main: pl.LazyFrame, aliases: List[str], start: str, end: str) -> pl.LazyFrame:
        """批量处理指数 Join (含 Broadcast 和 Mapping)"""
        # 1. 按数据源分组
        bind_groups = defaultdict(list)
        for alias in aliases:
            if alias not in self.registry: continue
            bind_groups[self.registry[alias].binding_key].append(self.registry[alias])

        for bind_key, alias_objs in bind_groups.items():
            if bind_key not in self.catalog: continue
            cat_config = self.catalog[bind_key]
            
            # 2. 按物理 Category 分组读取 (优化 IO)
            phys_cat_groups = defaultdict(list)
            for obj in alias_objs:
                phys_name = obj.source_name if obj.source_name else obj.name
                if phys_name in self.registry:
                    phys_cat_groups[self.registry[phys_name].category].append(obj)
                else:
                    phys_cat_groups["index_l1"].append(obj)

            for phys_cat, current_aliases in phys_cat_groups.items():
                # A. 读取
                if phys_cat == "index_l1":
                    idx_path = os.path.join(settings.L1_INDEX_DAILY)
                else:
                    idx_path = os.path.join(settings.L2_INDEX_POOL, f"category={phys_cat}")
                
                try:
                    q_idx = self._scan_with_type_enforcement(idx_path, settings.INDEX_COL)
                except Exception: continue

                # B. 基础过滤
                q_idx = q_idx.filter(
                    pl.col(settings.DATE_COL).is_between(
                        pl.lit(start).str.to_date(), pl.lit(end).str.to_date()
                    )
                )
                if "filter_val" in cat_config:
                    q_idx = q_idx.filter(pl.col(settings.INDEX_COL) == cat_config["filter_val"])

                # C. Select & Rename
                sel_exprs = [pl.col(settings.DATE_COL)]
                is_mapping = (cat_config["type"] in ["industry_map", "ts_index"])
                if is_mapping:
                    sel_exprs.append(pl.col(settings.INDEX_COL))
                
                for obj in current_aliases:
                    phys = obj.source_name if obj.source_name else obj.name
                    sel_exprs.append(pl.col(phys).alias(obj.name))
                
                q_idx = q_idx.select(sel_exprs)

                # D. Join 逻辑
                if cat_config["type"] in ["benchmark_filter", "ts_benchmark"]:
                    q_main = q_main.join(q_idx, on=settings.DATE_COL, how="left")
                    
                elif is_mapping:
                    # 获取 Join Key (Stock 表中的行业列名)
                    # 假设同一组 Alias 使用相同的 join_key
                    rep_def = current_aliases[0]
                    join_col = rep_def.join_key_factor
                    
                    if not join_col or join_col not in q_main.collect_schema().names():
                        raise RuntimeError(f"Missing mapping key '{join_col}' for {rep_def.name}")
                    
                    right_key = cat_config.get("key_col", settings.INDEX_COL)
                    
                    q_main = q_main.join(
                        q_idx,
                        left_on=[settings.DATE_COL, join_col],
                        right_on=[settings.DATE_COL, right_key],
                        how="left"
                    )
        return q_main

    def _scan_with_type_enforcement(self, path: str, id_col: str) -> pl.LazyFrame:
        """通用读取器：强制类型转换"""
        q = pl.scan_parquet(os.path.join(path, "**/*.parquet"))
        q = q.select(
            pl.col(id_col).cast(settings.CAT_TYPE),
            pl.col(settings.DATE_COL).cast(pl.Date),
            #cs.integer(),
            cs.decimal().cast(settings.FLOAT_TYPE),
            cs.float().cast(settings.FLOAT_TYPE),
            #cs.all().exclude([id_col, settings.DATE_COL, cs.decimal(), cs.float()])
        )
        return q