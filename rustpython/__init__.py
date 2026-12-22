"""Standalone Python-to-Rust transpiler (supported subset; not full CPython)."""
from .codegen import RustEmitter, RustTranspileError, transpile

__all__ = ["RustEmitter", "RustTranspileError", "transpile"]
__version__ = "0.1.0"
