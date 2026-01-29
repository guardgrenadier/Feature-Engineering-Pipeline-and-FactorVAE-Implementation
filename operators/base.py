from functools import wraps
import polars as pl
from config import settings
from engines.context import CompilationContext


# ==========================================
# 1. 动态分组键管理
# ==========================================
# 全局分组键，默认为股票代码
_CURRENT_GROUP_KEY = settings.STOCK_COL

def set_global_group_key(col_name: str):
    global _CURRENT_GROUP_KEY
    _CURRENT_GROUP_KEY = col_name

def get_global_group_key() -> str:
    return _CURRENT_GROUP_KEY


# ==========================================
# 2. 算子注册与编译拦截装饰器
# ==========================================
OPERATOR_REGISTRY = {}

def register_op(op_type='element'):
    """
    op_type: 'element' (无状态) | 'window' (有状态/屏障)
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

def register_op(op_type='element'):
    """
    op_type: 
      - 'element': 无状态算子 (如 add, sub)
      - 'window':  有状态算子 (如 delay, ts_mean)，需要拦截
    """
    def decorator(func):
        # 注册到全局字典供 DSL 解析使用
        OPERATOR_REGISTRY[func.__name__] = {
            "func": func,
            "type": op_type
        }

        @wraps(func)
        def wrapper(*args, **kwargs):
            # 1. 正常执行算子逻辑，生成 Polars Expr 对象
            raw_expr = func(*args, **kwargs)
            
            # 2. [核心] 编译拦截逻辑 ("算子即编译器")
            # 只有当：是 Window 算子 AND 上下文已激活 时触发
            compiler = CompilationContext.get_compiler()
            
            if compiler and op_type == 'window':
                # 获取表达式的唯一签名 (Polars Expr 的 str() 是包含逻辑结构的)
                signature = str(raw_expr)
                
                # 调用 Compiler 进行落地 (Materialize)
                # 这会将表达式存入 stages，并返回一个指向临时列的 pl.col() 引用
                return compiler._materialize(signature, raw_expr)
            
            # 否则直接返回原始表达式 (Eager模式或Element算子)
            return raw_expr
            
        return wrapper
    return decorator