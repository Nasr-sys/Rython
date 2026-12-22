from pathlib import Path
from .codegen import RustTranspileError, transpile


def compile_file(source: str | Path, output: str | Path) -> Path:
    source, output = Path(source), Path(output)
    try:
        text = source.read_text(encoding="utf-8")
    except OSError as exc:
        raise RustTranspileError(f"cannot read {source}: {exc}") from exc
    rust = transpile(text, str(source))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(rust, encoding="utf-8", newline="\n")
    return output
