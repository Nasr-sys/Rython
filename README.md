# Py2Rust — standalone Python-to-Rust transpiler

Py2Rust translates a statically constrained subset of Python into standalone Rust source. It uses Python's standard-library AST parser and has no third-party Python dependencies. It is **not** a complete Python implementation and does not claim that arbitrary CPython programs can be translated.

## Run

```sh
python py2rust.py input.py -o output.rs
python py2rust.py input.py --check
rustc --edition=2021 output.rs -o output
./output
```

## Current coverage

The implementation supports annotated functions and limited static inference; scalar values and operators; `if`/`else`, `while`, `for`/`range`, `break`/`continue`; tuples; typed lists, sets, and dictionaries; list indexing, assignment, and simple slices; and common container operations. List support includes append/extend/insert/remove/pop/reverse/sort/count/index, membership, concatenation, and repetition. The ordered dictionary representation supports indexing and assignment, membership, `get`, `pop`, `keys`, `values`, `items`, `update`, `clear`, and length. Container parameters to functions are passed as mutable borrows, so supported in-place mutations affect the caller's list or dictionary.

Regular positional function parameters may have trailing literal defaults. Calls may bind arguments positionally or by keyword, and `Optional`/`Option` annotations and `None` are supported for the documented subset. Scalar defaults and literal container defaults are accepted. See the compatibility notes below: this does not reproduce all Python argument-binding or object-identity semantics.

Other supported constructs include `input`, `print`, `len`, `ord`, `chr`, `int`, `float`, `str`, `bool`, numeric `abs`, `min`, `max`, `sum`, and `pow`; selected string methods (`lower`, `upper`, `strip`, `lstrip`, `rstrip`, `startswith`, `endswith`, `replace`); scalar f-strings; `assert`, `raise`, and restricted `try`/`except`/`else`/`finally` lowering.

Bare `import os` and `import cython` are accepted as compile-time no-ops. This permits source files that include `import cython` for annotations or tooling to proceed when no Cython feature is used. It does **not** implement `os` APIs, the Cython runtime, Cython decorators, `cdef`/`cpdef`, extension types, or Cython compiler directives. `from collections import HashMap/HashSet` maps to Rust standard-library containers.

## Compatibility boundary

Python is dynamically typed and relies on object identity, aliasing, reflection, import-time effects, exception hierarchies, and a large standard library. This Rust source emitter cannot provide “100% Python” compatibility. Unsupported syntax is rejected instead of silently approximated. Classes/inheritance, async/await, generators, comprehensions, dynamic objects, arbitrary imports, decorators, positional-only, keyword-only, variadic parameters, and full Python exception semantics are outside the supported subset. Calls that pass the same mutable container more than once are rejected to avoid unsound mutable aliasing; returning a borrowed container parameter is also rejected.

Mutable list/dictionary/set default values are constructed at each call where omitted, rather than being one shared object retained across calls as in Python. Do not rely on Python's shared mutable-default behavior. Keyword/default argument support is limited to ordinary parameters with trailing literal defaults; `**kwargs`, variadic arguments, and keyword-only parameters are unsupported. Some runtime behavior is Rust-like: exceptions use Rust panic handling, and invalid indexing/parsing may panic. Dictionary iteration preserves insertion order, but printing a dictionary uses Rust's debug representation rather than Python's `repr`. Container operations and typing are limited to statically represented element/key/value types.

## Layout

- `rustpython/codegen.py`: AST-to-Rust emitter and static checks.
- `rustpython/compiler.py`: file compilation API.
- `rustpython/__main__.py`: command-line interface.
- `tests/`: unit tests and compiler integration/stress fixtures.
- `runtime/`: separate runtime crate placeholder.

## Tests

```sh
python -m unittest discover -s tests -v
python -m compileall -q rustpython tests
```

The integration tests compile and execute generated Rust when `rustc` is available. `tests/fixtures/stress_1000.py` is a checked-in fixture over 1,000 source lines and 220 function bodies, exercising supported code-generation paths; passing that fixture does not imply compatibility with every Python program.
