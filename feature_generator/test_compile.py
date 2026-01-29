import polars as pl
import numpy as np
import hashlib
from functools import wraps
from typing import List, Dict, Any

# ==========================================
# 1. 模拟配置层 (config.py)
# ==========================================
class Cfg:
    STOCK_COL = 'stock_code'
    DATE_COL = 'dt'

# ==========================================
# 2. 模拟注册与基础层 (ops/base.py)
# ==========================================
OPERATOR_REGISTRY = {}

def register_op(op_type='element'):
    """
    op_type: 'element' (透明/无状态) | 'window' (屏障/有状态)
    """
    def decorator(func):
        OPERATOR_REGISTRY[func.__name__] = {
            "func": func,
            "type": op_type
        }
        @wraps(func)
        def wrapper(*args, **kwargs):
            return func(*args, **kwargs)
        return wrapper
    return decorator

# ==========================================
# 3. 模拟算子实现 (ops/signal_ops.py)
# ==========================================

# --- 透明算子 (可以无限嵌套) ---
@register_op('element')
def div(x, y):
    # 处理常数
    if not isinstance(y, pl.Expr):
        y = pl.lit(y)
    return x / (y + 1e-12)

@register_op('element')
def mul(x, y):
    return x * y

# --- 屏障算子 (涉及窗口/聚合，必须拆分) ---
@register_op('window')
def delay(x, d):
    d = int(d) # 确保参数类型
    return x.shift(d).over(Cfg.STOCK_COL)

@register_op('window')
def ts_mean(x, d):
    d = int(d)
    # 显式使用 forward fill 模拟真实场景
    return x.fill_null(strategy='forward').rolling_mean(window_size=d).over(Cfg.STOCK_COL)

# ==========================================
# 4. 核心编译器 (engines/compiler.py)
# ==========================================
class FactorCompiler:
    def __init__(self):
        # 这里的 layers 是一个列表，列表每项是一个 Dict {col_name: expr}
        # 代表一个计算阶段 (Stage)
        self.stages: List[Dict[str, pl.Expr]] = []
        self.expression_cache = {} # 简单的 CSE (公共子表达式消除)

    def compile(self, target_name: str, expr_str: str) -> List[Dict[str, pl.Expr]]:
        """
        编译入口：将字符串公式转换为分阶段的 Polars 表达式列表
        """
        self.stages = []
        self.expression_cache = {}
        
        # 1. 递归解析
        final_expr = self._parse_recursive(expr_str)
        
        # 2. 将最终结果放入一个新的 Stage
        self.stages.append({target_name: final_expr})
        
        return self.stages

    def _parse_recursive(self, expression: str):
        expression = expression.strip()
        
        # --- Base Case: 数字或列名 ---
        if '(' not in expression:
            try:
                return float(expression) # 处理数字常量
            except ValueError:
                return pl.col(expression) # 处理原始列名

        # --- Recursive Case: 函数调用 ---
        # 分离函数名和参数
        func_name_end = expression.index('(')
        func_name = expression[:func_name_end]
        args_str = expression[func_name_end + 1: -1]
        
        # 1. 解析参数字符串 (处理嵌套括号逗号)
        args_list_str = self._split_args_string(args_str)
        
        # 2. 递归编译参数
        # 如果参数里包含 Window 算子，这里递归回来时已经是 pl.col("__stage_x") 了
        computed_args = [self._parse_recursive(arg) for arg in args_list_str]
        
        # 3. 查找算子
        if func_name not in OPERATOR_REGISTRY:
            raise ValueError(f"Unknown operator: {func_name}")
        
        op_info = OPERATOR_REGISTRY[func_name]
        op_func = op_info["func"]
        op_type = op_info["type"]
        
        # 4. 生成当前层级的表达式
        current_expr = op_func(*computed_args)
        
        # === 核心逻辑：自动提升 (Auto-Staging) ===
        if op_type == 'window':
            return self._materialize_barrier(expression, current_expr)
        
        # 如果是 element 算子，直接返回表达式对象，允许被嵌入
        return current_expr

    def _materialize_barrier(self, expr_sig: str, expr_obj: pl.Expr) -> pl.Expr:
        """
        遇到 Window 算子，立即将其落地为一个临时列，并返回引用
        """
        # 1. 检查缓存
        if expr_sig in self.expression_cache:
            return pl.col(self.expression_cache[expr_sig])
        
        # 2. 生成临时列名 (使用 hash 避免过长)
        expr_hash = hashlib.md5(expr_sig.encode()).hexdigest()[:6]
        # 提取算子名方便调试
        op_name = expr_sig.split('(')[0]
        temp_col_name = f"_tmp_{op_name}_{expr_hash}"
        
        # 3. 创建一个新的 Stage (with_columns 块)
        # 为什么每次都新建？因为 Polars 的 Lazy Frame 会自动优化合并
        # 而我们需要保证依赖顺序绝对正确。
        self.stages.append({temp_col_name: expr_obj})
        
        # 4. 记录缓存
        self.expression_cache[expr_sig] = temp_col_name
        
        # 5. 返回对该临时列的引用
        return pl.col(temp_col_name)

    def _split_args_string(self, s):
        """
        辅助函数：正确分割逗号，忽略括号内的逗号
        e.g. "delay(vol, 1), 5" -> ["delay(vol, 1)", "5"]
        """
        args = []
        balance = 0
        current = []
        for char in s:
            if char == ',' and balance == 0:
                args.append("".join(current).strip())
                current = []
            else:
                if char == '(': balance += 1
                elif char == ')': balance -= 1
                current.append(char)
        if current:
            args.append("".join(current).strip())
        return args

# ==========================================
# 5. 测试主程序
# ==========================================
def run_test():
    print(">>> 开始测试：自动分层编译器 (Auto-Staging Compiler)")
    
    # 1. 构造 Dummy Data
    # 2只股票，10天数据
    df_raw = pl.DataFrame({
        Cfg.DATE_COL: list(range(10)) * 2,
        Cfg.STOCK_COL: ['A'] * 10 + ['B'] * 10,
        'vol': [100, 120, 110, 130, 150, 160, 140, 180, 200, 210] + # Stock A
               [50, 55, 60, 58, 62, 70, 75, 80, 85, 90]             # Stock B
    }).sort([Cfg.STOCK_COL, Cfg.DATE_COL]) # 必须排序以保证 rolling 正确
    
    # 转换为 LazyFrame 模拟真实环境
    lf = df_raw.lazy()
    
    # 2. 定义那个会让 Polars 报错的嵌套公式
    # 逻辑：成交量 / (过去5天(不含今天)的成交量均值)
    # delay(vol, 1) 是 Window
    # ts_mean(..., 5) 是 Window
    # div(..., ...) 是 Element
    target_formula = "div(vol, ts_mean(delay(vol, 1), 5))"
    target_col = "volume_ratio_5d"
    
    print(f"\n[目标公式]: {target_col} = {target_formula}")
    
    # 3. 实例化编译器并编译
    compiler = FactorCompiler()
    stages = compiler.compile(target_col, target_formula)
    
    print(f"\n[编译结果]: 共生成 {len(stages)} 个计算阶段")
    for i, stage in enumerate(stages):
        print(f"  Stage {i}:")
        for k, v in stage.items():
            print(f"    - {k} = {v}")

    # 4. 执行计算 (模拟 Engine)
    print("\n[执行计算图]...")
    for stage in stages:
        # 相当于 q = q.with_columns(...)
        lf = lf.with_columns(**stage)
    
    # 5. 收集结果
    # 我们只看 Stock A 的前几行
    res_df = lf.collect()
    
    print("\n[计算结果预览 (Stock A)]:")
    debug_cols = [Cfg.DATE_COL, 'vol', target_col]
    # 自动找出生成的临时列以便展示
    temp_cols = [c for c in res_df.columns if c.startswith('_tmp')]
    print(res_df.filter(pl.col(Cfg.STOCK_COL) == 'A').select(debug_cols + temp_cols).head(8))

    # 6. 验证正确性 (手动计算对比)
    # 手算 A 股第 6 天 (index 5, vol=160) 的值
    # delay(1) -> 前5天 vol: [100, 120, 110, 130, 150]
    # ts_mean(5) -> (100+120+110+130+150)/5 = 610/5 = 122
    # div -> 160 / 122 = 1.31147...
    
    # 获取 Polars 计算值
    # index 5 对应 date=5
    val_polars = res_df.filter((pl.col(Cfg.STOCK_COL)=='A') & (pl.col(Cfg.DATE_COL)==5))[target_col].item()
    val_manual = 160 / 122.0
    
    print(f"\n[验证]:")
    print(f"  Manual Calc (Day 5): 160 / mean(100..150) = {val_manual:.6f}")
    print(f"  Polars Calc (Day 5): {val_polars:.6f}")
    
    if abs(val_polars - val_manual) < 1e-5:
        print(">>> ✅ 测试通过！编译器逻辑正确处理了嵌套 Window 函数。")
    else:
        print(">>> ❌ 测试失败！数值不匹配。")

if __name__ == "__main__":
    run_test()