from typing import Optional, Any
from contextlib import contextmanager

class CompilationContext:
    """
    全局编译上下文，作为算子装饰器（Operators Decorators）与编译器（Compiler）之间的桥梁。
    当处于激活状态时，Window 类型的算子会自动触发“逻辑平铺（Flattening）”机制。
    """
    _compiler_instance: Optional[Any] = None

    @classmethod
    def enable(cls, compiler_instance: Any):
        """激活拦截器并绑定编译器实例"""
        cls._compiler_instance = compiler_instance

    @classmethod
    def disable(cls):
        """停用拦截器"""
        cls._compiler_instance = None

    @classmethod
    @contextmanager
    def use(cls, compiler_instance: Any):
        """上下文管理器接口，确保拦截器在使用后能自动关闭"""
        cls.enable(compiler_instance)
        try:
            yield
        finally:
            cls.disable()

    @classmethod
    def get_compiler(cls) -> Optional[Any]:
        """获取当前活跃的编译器实例。如果返回 None，则算子工作在 Eager 模式。"""
        return cls._compiler_instance