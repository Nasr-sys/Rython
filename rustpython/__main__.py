import argparse
import sys
from pathlib import Path
from .compiler import compile_file
from .codegen import RustTranspileError


def main(argv=None):
    p = argparse.ArgumentParser(prog="py2rust", description="Standalone Python subset to Rust transpiler")
    p.add_argument("source", help="input .py file")
    p.add_argument("-o", "--output", help="output .rs file")
    p.add_argument("--check", action="store_true", help="parse and validate without writing Rust")
    ns = p.parse_args(argv)
    src = Path(ns.source)
    out = Path(ns.output) if ns.output else src.with_suffix(".rs")
    try:
        if ns.check:
            from .codegen import transpile
            transpile(src.read_text(encoding="utf-8"), str(src))
            print(f"OK: {src}")
        else:
            compile_file(src, out)
            print(f"Rust generated: {out}")
    except (OSError, RustTranspileError) as exc:
        print(f"py2rust: error: {exc}", file=sys.stderr)
        return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
