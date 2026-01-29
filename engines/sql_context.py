import duckdb
import polars as pl
import polars.selectors as cs
from config import settings
import os

class SqlContext:
    def __init__(self):
        self.con = duckdb.connect(":memory:")
        # 设置内存限制，防止 Spill 太频繁
        self.con.execute("SET memory_limit='16GB'")
        self.con.execute("SET threads=24") # 根据 CPU 调整
        self.con.execute("SET preserve_insertion_order=false") # 允许并行处理打乱顺序（反正最后我们会 Sort）
        self._register_base_views()

    def _register_base_views(self):
        """注册基础视图 (Hive Partitioned)"""
        # 1. L1 Stock Daily
        # 注意: ashare_daily 文件夹通常是 dt=YYYY-MM-DD，DuckDB 读入后会有 dt 列
        self.con.execute(f"""
            CREATE OR REPLACE VIEW l1_stock AS 
            SELECT *, dt AS {settings.DATE_COL} FROM read_parquet('{settings.L1_STOCK_DAILY}/**/*.parquet', hive_partitioning=true)
        """)

        # 2. L1 Stock Minute
        # 注意: ashare_minute5 文件夹通常是 dt=YYYY-MM-DD，DuckDB 读入后会有 dt 列
        # 而 minute parquet 内部通常只有 datetime，没有 trade_date，所以必须从 dt 映射
        self.con.execute(f"""
            CREATE OR REPLACE VIEW l1_stock_minute AS 
            SELECT *, dt AS {settings.DATE_COL} FROM read_parquet('{settings.L1_STOCK_MINUTE}/**/*.parquet', hive_partitioning=true)
        """)


        # 3. L1 Index
        index_paths = []
        if os.path.exists(settings.L1_INDEX_MARKET):
            index_paths.append(f"SELECT * FROM read_parquet('{settings.L1_INDEX_MARKET}/**/*.parquet', hive_partitioning=true)")
        if os.path.exists(settings.L1_INDEX_CITIC):
            index_paths.append(f"SELECT * FROM read_parquet('{settings.L1_INDEX_CITIC}/**/*.parquet', hive_partitioning=true)")
        
        if index_paths:
            union_sql = " UNION ALL BY NAME ".join(index_paths)
            self.con.execute(f"CREATE OR REPLACE VIEW l1_index AS {union_sql}")
        else:
            print("[Warning] No L1 Index data found.")

    def register_external_view(self, view_name: str, path: str, filter_clause: str = None, is_hive: bool = True):
        """动态注册外部视图"""
        # 如果不是 hive，通常是单文件，不需要 **/*.parquet 通配符 (视具体路径而定)
        hive_opt = "true" if is_hive else "false"

        base_sql = f"SELECT * FROM read_parquet('{path}', hive_partitioning={hive_opt})"

        if filter_clause:
            sql = f"SELECT * FROM ({base_sql}) WHERE {filter_clause}"
        else:
            sql = base_sql
        
        self.con.execute(f"CREATE OR REPLACE VIEW {view_name} AS {sql}")

    def execute_to_lazy(self, query: str, id_col: str = settings.STOCK_COL) -> pl.LazyFrame:
        """执行 SQL 并零拷贝转为 Polars LazyFrame"""    
        try:
            # 1. DuckDB 执行 -> Arrow Table (内存驻留)
            arrow_table = self.con.sql(query).arrow()
            
            # 2. 转换为 LazyFrame
            lf = pl.from_arrow(arrow_table).lazy()
            
            # 3. 立即释放 Arrow 内存引用并强制回收
            del arrow_table
            import gc
            gc.collect()
            
            # 3. 类型强制转换 (Type Enforcement)
            # 这步操作是 Lazy 的，会在后续 collect 时融合执行
 
            # 基础类型转换 (使用 with_columns 以保留 st_status 等 Boolean 列)
            lf = lf.with_columns([
                pl.col(id_col).cast(settings.CAT_TYPE),
                pl.col(settings.DATE_COL).cast(settings.DATE_TYPE),
                cs.float().cast(settings.FLOAT_TYPE),
                cs.decimal().cast(settings.FLOAT_TYPE),
                cs.integer().cast(settings.INT_TYPE),
            ])
            
            if settings.DATETIME_COL in lf.collect_schema().names():
                lf = lf.with_columns(pl.col(settings.DATETIME_COL).cast(settings.DATETIME_TYPE))
            
            # 4. 标记有序 (SQLBuilder 最后保证了 ORDER BY date, id)
            lf = lf.set_sorted(settings.DATE_COL)

            return lf

        except Exception as e:
            print(f"[SQL Error]\n{query}")
            raise e