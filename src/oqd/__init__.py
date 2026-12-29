from .program import Program
from .reader import OnnxReader, Reader

__version__ = "1.0.0"
__all__ = ["Compiler", "OnnxReader", "Program", "Reader", "compile_vectors"]


def __getattr__(name):
    if name in ("Compiler", "compile_vectors"):
        from . import compiler

        return getattr(compiler, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
