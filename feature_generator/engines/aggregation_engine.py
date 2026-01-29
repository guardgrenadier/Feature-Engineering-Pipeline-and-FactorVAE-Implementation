import polars as pl
from engines.aggregation_operators import AGG_OPERATOR_MAP


def parse_agg_expression_to_polars(expression: str) -> pl.Expr:
    """
    递归解析聚合表达式字符串，并返回一个Polars聚合表达式。
    例子: "vwap(close, volume)" -> (pl.col('close') * pl.col('volume')).sum() / pl.col('volume').sum()
    """
    expression = expression.strip()

    # 基础情况: 只是一个列名 (例如在 sum(volume) 中, volume是参数)
    if '(' not in expression:
        # 在聚合的上下文中，裸字符串通常是列名参数
        try:
            # 尝试转为数字（例如 delay(close, 5) 中的 5）
            return int(expression)
        except ValueError:
            # 否则视为列名
            return pl.col(expression)

    # 递归情况: 函数调用
    if '(' in expression and expression.endswith(')'):
        func_name = expression[:expression.index('(')]
        args_str = expression[expression.index('(') + 1: -1]

        # 解析参数 (与之前的引擎相同)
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

        # 递归解析参数
        computed_args = [parse_agg_expression_to_polars(arg) for arg in args]

        # 调用算子函数
        if func_name in AGG_OPERATOR_MAP:
            return AGG_OPERATOR_MAP[func_name](*computed_args)
        else:
            raise ValueError(f"Unknown aggregation function: {func_name}")

    raise ValueError(f"Invalid aggregation expression: {expression}")

