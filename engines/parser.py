import ast

class VariableVisitor(ast.NodeVisitor):
    def __init__(self):
        self.variables = set()

    def visit_Call(self, node):
        """
        遇到函数调用 (如 sub(a, b))：
        1. 忽略 node.func (即函数名 'sub')
        2. 只递归访问 node.args (参数 'a', 'b')
        """
        for arg in node.args:
            self.visit(arg)
        # 注意：这里不调用 self.generic_visit(node)，否则会自动访问 func
        
        # 处理关键字参数 (如果有)
        for keyword in node.keywords:
            self.visit(keyword.value)

    def visit_Name(self, node):
        """
        遇到变量名 (如 close)：
        加入集合
        """
        # 排除像 True/False/None 这样的常量 (Python 3.x 中它们是 NameConstant，但在某些版本或上下文中可能表现不同，加一层 id 过滤更稳健)
        if node.id not in {'True', 'False', 'None'}:
            self.variables.add(node.id)

    # 可以根据需要添加其他节点的处理，比如 BinOp (a + b)
    # 但由于我们的 DSL 是函数式的 (add(a,b))，visit_Call 是核心

def extract_variables(expression: str) -> set:
    """
    基于 AST 的变量提取器 (上下文感知版)
    能够区分 函数名(operator) 和 变量名(feature)。
    """
    if not expression or not isinstance(expression, str):
        return set()
    
    try:
        tree = ast.parse(expression)
    except SyntaxError:
        # 如果解析失败，可能是单个列名，直接返回
        return {expression}
        
    visitor = VariableVisitor()
    visitor.visit(tree)
    return visitor.variables