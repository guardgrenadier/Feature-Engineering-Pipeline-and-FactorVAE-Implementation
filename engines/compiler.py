import polars as pl
import hashlib
from typing import List, Dict
from operators.base import OPERATOR_REGISTRY
# 导入算子以确保注册生效
import operators.signal_operators 
import operators.process_operators
from engines.context import CompilationContext

class FactorCompiler:
    def __init__(self):
        # 存储计算步骤的列表，每一项是 {col_name: expr}
        self.stages: List[Dict[str, pl.Expr]] = []
        # 全局去重缓存 {signature_hash: temp_col_name}
        self.expression_cache = {}

    def reset(self):
        """重置编译器状态 (用于新批次开始前)"""
        self.stages = []
        self.expression_cache = {}

    def flush(self, lf: pl.LazyFrame) -> pl.LazyFrame:
        """
        [增量计算核心] 将当前累积的所有计算步骤 (Stages) 物理写入 LazyFrame。
        完成后清空 stages，确保不会重复写入。
        """
        if not self.stages:
            return lf
            
        current_lf = lf
        for stage in self.stages:
            if stage:
                current_lf = current_lf.with_columns(**stage)
        
        self.stages = [] # 写入后清空
        return current_lf

    def compile(self, target_name: str, expr_str: str) -> None:
        """
        编译 DSL 字符串。
        结果会直接追加到 self.stages 中。
        """
        
        CompilationContext.enable(self)
        try:
            final_expr = self._parse_recursive(expr_str)
            # 将最终结果作为最后一步加入
            self.stages.append({target_name: final_expr})
        finally:
            CompilationContext.disable()

    def _materialize(self, signature: str, expr: pl.Expr) -> pl.Expr:
        """
        [被 ops 装饰器调用]
        将表达式落地为中间变量，实现去重和解耦。
        """
        # 1. 计算指纹
        sig_hash = hashlib.md5(signature.encode()).hexdigest()[:12]
        
        # 2. 查缓存 (Global CSE)
        if signature in self.expression_cache:
            return pl.col(self.expression_cache[signature])
            
        # 3. 未命中：生成临时列
        # 为了调试方便，可以包含部分算子信息，这里简化为纯 hash
        temp_name = f"_tmp_{sig_hash}"
        
        self.stages.append({temp_name: expr})
        self.expression_cache[signature] = temp_name
        
        return pl.col(temp_name)

    def _parse_recursive(self, expression: str):
        """递归解析 DSL 字符串"""
        expression = expression.strip()
        
        # Base Case: No function call
        if '(' not in expression:
            # 1. Quoted string -> string literal
            if (expression.startswith("'") and expression.endswith("'")) or \
               (expression.startswith('"') and expression.endswith('"')):
                return expression[1:-1]
            
            # 2. Number -> float/int
            try:
                # 尝试转为数字，如果是 5.0 这种
                if '.' in expression:
                    return float(expression)
                return int(expression)
            except ValueError:
                # 3. Otherwise -> column
                return pl.col(expression)

        # Parse Function
        func_end = expression.index('(')
        func_name = expression[:func_end]
        args_str = expression[func_end + 1: -1]
        args_list = self._split_args(args_str)
        
        pos_args = []
        kw_args = {}
        
        for arg in args_list:
            # 识别 Key=Value 形式 (且不能包含在内部函数调用中)
            if '=' in arg and '(' not in arg.split('=', 1)[0]:
                parts = arg.split('=', 1)
                k = parts[0].strip()
                v_str = parts[1].strip()
                kw_args[k] = self._parse_recursive(v_str)
            else:
                pos_args.append(self._parse_recursive(arg))
        
        if func_name not in OPERATOR_REGISTRY:
            raise ValueError(f"Unknown Op: {func_name}")
            
        op_info = OPERATOR_REGISTRY[func_name]
        
        # 执行算子函数 (兼容位置和关键字参数)
        current_expr = op_info["func"](*pos_args, **kw_args)
        
        if op_info["type"] == 'window':
            # DSL 模式下手动触发落地
            return self._materialize(str(current_expr), current_expr)
        
        return current_expr

    def _split_args(self, s):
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
        if current: args.append("".join(current).strip())
        return args