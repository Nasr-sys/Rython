"""Standalone Rust source emitter for a deliberately small Python subset.

It uses only Python standard-library AST facilities and rejects unsupported
semantics instead of silently generating incorrect code.
"""

import ast
import json
import os


class RustTranspileError(ValueError):
    """Raised when source uses syntax outside the experimental Rust subset."""


def _unsupported(node, message):
    line = getattr(node, "lineno", None)
    if line is None:
        position = getattr(node, "pos", None)
        if position and len(position) > 1:
            line = position[1]
    where = f" at line {line}" if line is not None else ""
    raise RustTranspileError(f"unsupported Python construct{where}: {message}")


_TYPE_MAP = {
    "int": "i64",
    "float": "f64",
    "bool": "bool",
    "str": "String",
    "bytes": "Vec<u8>",
    "None": "()",
    "NoneType": "()",
}

_RUST_KEYWORDS = {
    "as", "async", "await", "break", "const", "continue", "crate", "dyn",
    "else", "enum", "extern", "false", "fn", "for", "if", "impl", "in",
    "let", "loop", "match", "mod", "move", "mut", "pub", "ref", "return",
    "Self", "self", "static", "struct", "super", "trait", "true", "type",
    "union", "unsafe", "use", "where", "while",
}


def _ident(name):
    return f"r#{name}" if name in _RUST_KEYWORDS else name


class RustEmitter:
    def __init__(self):
        self.lines = []
        self.indent = 0
        self.env = {}
        self.globals = {}
        self.function_signatures = {}
        self.container_parameters = set()

    def write(self, line=""):
        self.lines.append("    " * self.indent + line if line else "")

    @staticmethod
    def _generic_args(typ, prefix):
        if not typ.startswith(prefix + "<") or not typ.endswith(">"):
            return None
        body = typ[len(prefix) + 1:-1]
        parts, depth, start = [], 0, 0
        for index, char in enumerate(body):
            if char == "<": depth += 1
            elif char == ">": depth -= 1
            elif char == "," and depth == 0:
                parts.append(body[start:index].strip()); start = index + 1
        parts.append(body[start:].strip())
        return parts

    def _dict_types(self, typ):
        parts = self._generic_args(typ, "__PyDict")
        return parts if parts and len(parts) == 2 else None

    def _type_compatible(self, actual, expected):
        if actual == expected or {actual, expected} <= {"i64", "f64"}:
            return True
        option = self._generic_args(expected, "Option") if expected.startswith("Option<") else None
        return bool(option and len(option) == 1 and actual == option[0])

    def _is_container_type(self, typ):
        return typ.startswith(("Vec<", "__PyDict<", "std::collections::HashSet<"))

    def _call_argument_expr(self, node, typ):
        if self._is_container_type(typ):
            if isinstance(node, ast.Name) and node.id in getattr(self, "container_parameters", set()):
                return f"&mut *{_ident(node.id)}"
            return f"&mut ({self.expr(node, expected=typ)})"
        actual = self.infer_expr_type(node, expected=typ)
        value = self.expr(node, expected=typ)
        if actual == "i64" and typ == "f64": return f"({value}) as f64"
        return value

    def annotation_type(self, node):
        if isinstance(node, ast.Name):
            name = node.id
        elif isinstance(node, ast.Subscript):
            base = node.value.id if isinstance(node.value, ast.Name) else None
            args = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            if base in ("Option", "Optional") and len(args) == 1:
                return f"Option<{self.annotation_type(args[0])}>"
            if base == "list" and len(args) == 1:
                return f"Vec<{self.annotation_type(args[0])}>"
            if base == "set" and len(args) == 1:
                return f"std::collections::HashSet<{self.annotation_type(args[0])}>"
            if base == "dict" and len(args) == 2:
                key, value = (self.annotation_type(arg) for arg in args)
                return f"__PyDict<{key}, {value}>"
            if base == "tuple" and args:
                if len(args) == 2 and isinstance(args[1], ast.Constant) and args[1].value is Ellipsis:
                    _unsupported(node, "variadic tuple annotations are not supported; use a fixed tuple")
                return "(" + ", ".join(self.annotation_type(arg) for arg in args) + ("," if len(args) == 1 else "") + ")"
            _unsupported(node, "container annotations support list[T], set[T], dict[K, V], and fixed tuple[T, ...]")
        elif isinstance(node, ast.Constant) and node.value is None:
            name = "None"
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            name = node.value
        else:
            _unsupported(node, "type annotations must be int, float, bool, str, bytes, or None")
        try:
            return _TYPE_MAP[name]
        except KeyError:
            _unsupported(node, f"type annotation {name!r} is not supported")

    def infer_expr_type(self, node, expected=None):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool): return "bool"
            if isinstance(node.value, int): return "i64"
            if isinstance(node.value, float): return "f64"
            if isinstance(node.value, str): return "String"
            if isinstance(node.value, bytes): return "Vec<u8>"
            if node.value is None:
                return expected if expected and expected.startswith("Option<") else "()"
        elif isinstance(node, ast.JoinedStr):
            for part in node.values:
                if isinstance(part, ast.FormattedValue):
                    typ = self.infer_expr_type(part.value)
                    if typ not in ("String", "i64", "f64", "bool"):
                        _unsupported(part, f"f-string formatting is not supported for {typ}")
                    if part.format_spec is not None:
                        _unsupported(part, "f-string format specifications are not supported yet")
                elif not isinstance(part, ast.Constant) or not isinstance(part.value, str):
                    _unsupported(part, "unsupported f-string segment")
            return "String"
        elif isinstance(node, ast.Name):
            if node.id in self.env: return self.env[node.id]
            if node.id in self.globals: return self.globals[node.id]
            _unsupported(node, f"unknown variable {node.id!r}")
        elif isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.Not): return "bool"
            return self.infer_expr_type(node.operand)
        elif isinstance(node, ast.List):
            if not node.elts:
                inferred = getattr(self, "empty_list_types", {}).get(id(node))
                if inferred is None and expected and expected.startswith("Vec<"):
                    inferred = expected[4:-1]
                if inferred is None: _unsupported(node, "empty list needs an inferable element type (for example, append(1))")
                return f"Vec<{inferred}>"
            types = [self.infer_expr_type(item) for item in node.elts]
            if len(set(types)) != 1: _unsupported(node, "list elements must have one static type")
            return f"Vec<{types[0]}>"
        elif isinstance(node, ast.Set):
            if not node.elts:
                if expected and expected.startswith("std::collections::HashSet<"):
                    return expected
                _unsupported(node, "empty set literals need an annotation")
            types = [self.infer_expr_type(item) for item in node.elts]
            if len(set(types)) != 1: _unsupported(node, "set elements must have one static type")
            return f"std::collections::HashSet<{types[0]}>"
        elif isinstance(node, ast.Tuple):
            types = [self.infer_expr_type(item) for item in node.elts]
            return "(" + ", ".join(types) + ("," if len(types) == 1 else "") + ")"
        elif isinstance(node, ast.Dict):
            if not node.keys:
                if expected and expected.startswith("__PyDict<"):
                    return expected
                inferred = getattr(self, "empty_dict_types", {}).get(id(node))
                if inferred:
                    return f"__PyDict<{inferred[0]}, {inferred[1]}>"
                _unsupported(node, "empty dict literals need an annotation or inferable insert() calls")
            kt = [self.infer_expr_type(item) for item in node.keys]
            vt = [self.infer_expr_type(item) for item in node.values]
            if len(set(kt)) != 1 or len(set(vt)) != 1: _unsupported(node, "dict keys and values must each have one static type")
            return f"__PyDict<{kt[0]}, {vt[0]}>"
        elif isinstance(node, ast.Subscript):
            typ = self.infer_expr_type(node.value)
            if isinstance(node.slice, ast.Slice) and typ.startswith("Vec<"):
                if node.slice.step is not None and not (isinstance(node.slice.step, ast.Constant) and node.slice.step.value == 1):
                    _unsupported(node, "slice step must be omitted or 1")
                return typ
            if typ.startswith("Vec<"):
                if self.infer_expr_type(node.slice) != "i64": _unsupported(node.slice, "list indexes must be integers")
                return typ[4:-1]
            if typ.startswith("__PyDict<"):
                key_type, value_type = self._dict_types(typ)
                if self.infer_expr_type(node.slice) != key_type: _unsupported(node.slice, "dictionary key type mismatch")
                return value_type
            if typ.startswith("("):
                parts = typ[1:-1].split(", ")
                if not isinstance(node.slice, ast.Constant) or not isinstance(node.slice.value, int):
                    _unsupported(node, "tuple indexes must be integer literals")
                i = node.slice.value if node.slice.value >= 0 else len(parts) + node.slice.value
                if not 0 <= i < len(parts): _unsupported(node, "tuple index out of range")
                return parts[i]
            _unsupported(node, f"indexing is unsupported for {typ}")
        elif isinstance(node, ast.Compare):
            if len(node.ops) == 1 and isinstance(node.ops[0], (ast.In, ast.NotIn)):
                item_type = self.infer_expr_type(node.left)
                container_type = self.infer_expr_type(node.comparators[0])
                if container_type.startswith("Vec<") and item_type != container_type[4:-1]:
                    _unsupported(node, "list membership type mismatch")
                if container_type.startswith("__PyDict<"):
                    if item_type != self._dict_types(container_type)[0]: _unsupported(node, "dictionary membership key type mismatch")
                if container_type.startswith("std::collections::HashSet<"):
                    if item_type != self._generic_args(container_type, "std::collections::HashSet")[0]: _unsupported(node, "set membership type mismatch")
                if container_type == "String" and item_type != "String": _unsupported(node, "string membership expects a string operand")
                return "bool"
            if len(node.ops) != 1: _unsupported(node, "chained comparisons are not supported")
            a, b = self.infer_expr_type(node.left), self.infer_expr_type(node.comparators[0])
            op = node.ops[0]
            if isinstance(op, (ast.Is, ast.IsNot)) and not ((a.startswith("Option<") and b == "()") or (b.startswith("Option<") and a == "()")) and (a != "()" or b != "()"):
                _unsupported(node, "identity comparisons are supported only for the None singleton")
            if isinstance(op, (ast.Is, ast.IsNot)) and ((a.startswith("Option<") and b == "()") or (b.startswith("Option<") and a == "()")):
                return "bool"
            if a == "String" and not isinstance(op, (ast.Eq, ast.NotEq)):
                _unsupported(node, "string ordering comparisons are not included in this stage")
            if a != b and not ({a, b} <= {"i64", "f64"}): _unsupported(node, f"cannot compare {a} with {b}")
            return "bool"
        elif isinstance(node, ast.BoolOp):
            if any(self.infer_expr_type(v) != "bool" for v in node.values):
                _unsupported(node, "and/or currently require boolean operands")
            return "bool"
        elif isinstance(node, ast.BinOp):
            a, b = self.infer_expr_type(node.left), self.infer_expr_type(node.right)
            if isinstance(node.op, ast.Add) and a == b == "String": return "String"
            if isinstance(node.op, ast.Add) and (a == "String" or b == "String"):
                _unsupported(node, "only str + str concatenation is supported for strings")
            if isinstance(node.op, ast.Add) and a == b == "Vec<u8>": return "Vec<u8>"
            if isinstance(node.op, ast.Add) and a == b and a.startswith("Vec<"):
                return a
            if isinstance(node.op, ast.Mult) and ((a.startswith("Vec<") or a == "String") and b == "i64" or (b.startswith("Vec<") or b == "String") and a == "i64"):
                return a if a != "i64" else b
            if isinstance(node.op, ast.Div): return "f64"
            if a == b: return a
            if {a, b} <= {"i64", "f64"}: return "f64"
            _unsupported(node, f"incompatible operand types {a} and {b}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                receiver_type, method = self.infer_expr_type(node.func.value), node.func.attr
                if node.keywords: _unsupported(node, "method calls with keyword arguments are not supported")
                if receiver_type == "String":
                    arities = {"lower": 0, "upper": 0, "strip": 0, "lstrip": 0, "rstrip": 0,
                               "startswith": 1, "endswith": 1, "replace": 2}
                    if method in arities and len(node.args) == arities[method]:
                        if any(self.infer_expr_type(arg) != "String" for arg in node.args):
                            _unsupported(node, f"str.{method}() expects string arguments")
                        return "bool" if method in ("startswith", "endswith") else "String"
                if receiver_type.startswith("Vec<") and method == "copy" and not node.args:
                    return receiver_type
                if receiver_type.startswith("Vec<") and method == "contains" and len(node.args) == 1:
                    if self.infer_expr_type(node.args[0]) != receiver_type[4:-1]:
                        _unsupported(node, "list membership type mismatch")
                    return "bool"
                if receiver_type.startswith("Vec<") and method == "pop" and len(node.args) <= 1:
                    if node.args and self.infer_expr_type(node.args[0]) != "i64":
                        _unsupported(node, "list.pop(index) expects an integer index")
                    return receiver_type[4:-1]
                if receiver_type.startswith("Vec<") and method in ("count", "index") and len(node.args) == 1:
                    if self.infer_expr_type(node.args[0]) != receiver_type[4:-1]:
                        _unsupported(node, f"list.{method}() value type mismatch")
                    return "i64"
                if receiver_type.startswith("__PyDict<"):
                    key_type, value_type = self._dict_types(receiver_type)
                    if method in ("get", "pop") and 1 <= len(node.args) <= 2:
                        if self.infer_expr_type(node.args[0]) != key_type:
                            _unsupported(node.args[0], f"dict.{method}() key type mismatch")
                        if len(node.args) == 2:
                            default_type = self.infer_expr_type(node.args[1], expected=value_type)
                            if default_type != value_type:
                                _unsupported(node.args[1], f"dict.{method}() default must have type {value_type}")
                            return value_type
                        return f"Option<{value_type}>" if method == "get" else value_type
                    if method in ("keys", "values", "items") and not node.args:
                        item_type = key_type if method == "keys" else value_type if method == "values" else f"({key_type}, {value_type})"
                        return f"Vec<{item_type}>"
                    if method == "copy" and not node.args:
                        return receiver_type
                if receiver_type.startswith("Option<"):
                    inner = self._generic_args(receiver_type, "Option")[0]
                    if method in ("is_some", "is_none") and not node.args: return "bool"
                    if method == "unwrap" and not node.args: return inner
                    if method == "unwrap_or" and len(node.args) == 1:
                        if self.infer_expr_type(node.args[0], expected=inner) != inner:
                            _unsupported(node.args[0], f"Option default must have type {inner}")
                        return inner
                _unsupported(node, f"method {method!r} is not supported for {receiver_type}")
            if not isinstance(node.func, ast.Name):
                _unsupported(node, "calls require a known function name and positional arguments")
            if node.func.id in self.function_signatures:
                params, result = self.function_signatures[node.func.id]
                args = self._resolved_call_arguments(node, node.func.id)
                for arg, expected in zip(args, params):
                    actual = self.infer_expr_type(arg, expected=expected)
                    if not self._type_compatible(actual, expected):
                        _unsupported(arg, f"call argument expects {expected}, got {actual}")
                return result
            name = node.func.id
            if name == "input":
                if len(node.args) > 1 or node.keywords:
                    _unsupported(node, "input() accepts zero or one positional prompt")
                if node.args and self.infer_expr_type(node.args[0]) != "String":
                    _unsupported(node, "input() prompt must be a string")
                self.uses_input = True
                return "String"
            if name in ("min", "max"):
                if not node.args or node.keywords: _unsupported(node, f"{name}() requires positional arguments")
                types = [self.infer_expr_type(arg) for arg in node.args]
                if len(types) == 1 and types[0] == "Vec<i64>": return "i64"
                if all(t == types[0] for t in types) and types[0] in ("i64", "f64"): return types[0]
                _unsupported(node, f"{name}() supports homogeneous numeric arguments or list[int]")
            if name == "abs" and len(node.args) == 1 and not node.keywords:
                typ = self.infer_expr_type(node.args[0])
                if typ in ("i64", "f64"): return typ
                _unsupported(node, "abs() expects a number")
            if name == "pow" and len(node.args) == 2 and not node.keywords:
                types = [self.infer_expr_type(arg) for arg in node.args]
                if all(t == "i64" for t in types): return "i64"
                if all(t in ("i64", "f64") for t in types): return "f64"
                _unsupported(node, "pow() expects numeric arguments")
            if name == "sum" and 1 <= len(node.args) <= 2 and not node.keywords:
                typ = self.infer_expr_type(node.args[0])
                if typ not in ("Vec<i64>", "Vec<f64>"):
                    _unsupported(node, "sum() currently expects a numeric list")
                item = typ[4:-1]
                if len(node.args) == 2 and self.infer_expr_type(node.args[1]) != item:
                    _unsupported(node, "sum() start value must match the list element type")
                return item
            if len(node.args) != 1 or node.keywords:
                _unsupported(node, f"builtin {name!r} expects one positional argument")
            typ = self.infer_expr_type(node.args[0])
            if name == "len" and (typ in ("String", "Vec<u8>") or typ.startswith(("Vec<", "std::collections::", "__PyDict<", "("))): return "i64"
            if name == "ord" and typ == "String": return "i64"
            if name == "chr" and typ == "i64": return "String"
            if name == "int" and typ in ("String", "i64", "f64", "bool"):
                if typ == "String": self.uses_parse = True
                return "i64"
            if name == "float" and typ in ("String", "i64", "f64", "bool"):
                if typ == "String": self.uses_parse = True
                return "f64"
            if name == "str" and typ in ("String", "i64", "f64", "bool"): return "String"
            if name == "bool" and typ in ("String", "i64", "f64", "bool", "Vec<u8>"):
                return "bool"
            _unsupported(node, f"builtin {name!r} is unsupported for {typ}")
        elif isinstance(node, ast.IfExp):
            a, b = self.infer_expr_type(node.body), self.infer_expr_type(node.orelse)
            if a == b: return a
            if {a, b} <= {"i64", "f64"}: return "f64"
        _unsupported(node, f"expression {type(node).__name__} is not supported")

    def truth_expr(self, node):
        typ, value = self.infer_expr_type(node), self.expr(node)
        if typ == "bool": return value
        if typ == "i64": return f"({value} != 0)"
        if typ == "f64": return f"({value} != 0.0)"
        if typ == "()": return "false"
        if typ.startswith("Option<"): return f"({value}.is_some())"
        if typ == "String" or typ == "Vec<u8>" or typ.startswith(("Vec<", "std::collections::", "__PyDict<")):
            return f"(!{value}.is_empty())"
        _unsupported(node, f"truth testing is unsupported for {typ}")

    def expr(self, node, expected=None):
        if expected and expected.startswith("Option<"):
            actual = self.infer_expr_type(node, expected=expected)
            inner = self._generic_args(expected, "Option")[0]
            if actual == inner:
                return f"Some({self.expr(node, expected=inner)})"
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool): return "true" if node.value else "false"
            if isinstance(node.value, str):
                if any(0xD800 <= ord(c) <= 0xDFFF for c in node.value): _unsupported(node, "lone surrogate cannot be represented by Rust String")
                return f"String::from({json.dumps(node.value, ensure_ascii=True)})"
            if isinstance(node.value, bytes): return "vec![" + ", ".join(f"{b}u8" for b in node.value) + "]"
            if node.value is None: return "None" if expected and expected.startswith("Option<") else "()"
            if isinstance(node.value, (int, float)):
                value = repr(node.value)
                return f"({value} as f64)" if expected == "f64" and isinstance(node.value, int) else value
        elif isinstance(node, ast.JoinedStr):
            format_parts = []
            values = []
            for part in node.values:
                if isinstance(part, ast.Constant):
                    format_parts.append(part.value.replace("{", "{{").replace("}", "}}"))
                else:
                    format_parts.append("{:?}" if part.conversion == 114 else "{}")
                    values.append(self.expr(part.value))
            template = json.dumps("".join(format_parts), ensure_ascii=True)
            suffix = ", " + ", ".join(values) if values else ""
            return f"format!({template}{suffix})"
        elif isinstance(node, ast.Name): return _ident(node.id)
        elif isinstance(node, ast.List):
            if not node.elts and expected and expected.startswith("Vec<"):
                return f"Vec::<{expected[4:-1]}>::new()"
            return "vec![" + ", ".join(self.expr(x) for x in node.elts) + "]"
        elif isinstance(node, ast.Set):
            if not node.elts and expected and expected.startswith("std::collections::HashSet<"):
                inner = expected[len("std::collections::HashSet<"):-1]
                return f"std::collections::HashSet::<{inner}>::new()"
            return "std::collections::HashSet::from([" + ", ".join(self.expr(x) for x in node.elts) + "])"
        elif isinstance(node, ast.Dict):
            if not node.keys and expected and expected.startswith("__PyDict<"):
                inner = expected[len("__PyDict<"):-1]
                return f"__PyDict::<{inner}>::new()"
            return "__PyDict::from([" + ", ".join(f"({self.expr(k)}, {self.expr(v)})" for k, v in zip(node.keys, node.values)) + "])"
        elif isinstance(node, ast.Tuple): return "(" + ", ".join(self.expr(x) for x in node.elts) + ("," if len(node.elts) == 1 else "") + ")"
        elif isinstance(node, ast.Subscript):
            base, typ = self.expr(node.value), self.infer_expr_type(node.value)
            if isinstance(node.slice, ast.Slice) and typ.startswith("Vec<"):
                start = self.expr(node.slice.lower) if node.slice.lower else "0i64"
                end = self.expr(node.slice.upper) if node.slice.upper else "__py_len"
                return f"({{ let __py_seq = &({base}); let __py_len = __py_seq.len() as i64; let __py_start_raw = ({start}) as i64; let __py_end_raw = ({end}) as i64; let __py_start = if __py_start_raw < 0 {{ (__py_len + __py_start_raw).max(0) }} else {{ __py_start_raw.min(__py_len) }}; let __py_end = if __py_end_raw < 0 {{ (__py_len + __py_end_raw).max(0) }} else {{ __py_end_raw.min(__py_len) }}; __py_seq.get(__py_start as usize..__py_end as usize).unwrap_or(&[]).to_vec() }})"
            if typ.startswith("Vec<"):
                return f"({{ let __py_seq = &({base}); let __py_raw = ({self.expr(node.slice)}) as i64; let __py_index = if __py_raw < 0 {{ __py_seq.len() as i64 + __py_raw }} else {{ __py_raw }}; __py_seq.get(__py_index as usize).expect(\"list index out of range\").clone() }})"
            if typ.startswith("__PyDict<"):
                return f"({base}.get(&{self.expr(node.slice)}).expect(\"missing dictionary key\").clone())"
            if typ.startswith("("):
                parts = typ[1:-1].split(", "); i = node.slice.value
                if i < 0: i += len(parts)
                return f"({base}.{i}.clone())"
        elif isinstance(node, ast.UnaryOp):
            v = self.expr(node.operand)
            if isinstance(node.op, ast.USub): return f"(-{v})"
            if isinstance(node.op, ast.UAdd): return v
            if isinstance(node.op, ast.Not):
                typ = self.infer_expr_type(node.operand)
                if typ == "String" or typ.startswith(("Vec<", "std::collections::", "__PyDict<")): return f"({v}.is_empty())"
                if typ == "()": return "true"
                return f"(!{self.truth_expr(node.operand)})"
        elif isinstance(node, ast.BinOp):
            a, b = self.infer_expr_type(node.left), self.infer_expr_type(node.right)
            x, y = self.expr(node.left), self.expr(node.right)
            if isinstance(node.op, ast.Div): return f"(({x}) as f64 / ({y}) as f64)"
            if isinstance(node.op, ast.Add) and a == b == "String": return f"format!(\"{{}}{{}}\", {x}, {y})"
            if isinstance(node.op, ast.Add) and a == b == "Vec<u8>": return f"({x}.iter().chain({y}.iter()).copied().collect::<Vec<u8>>())"
            if isinstance(node.op, ast.Add) and a == b and a.startswith("Vec<"):
                return f"({x}).iter().chain(({y}).iter()).cloned().collect::<Vec<_>>()"
            if isinstance(node.op, ast.Mult) and (a.startswith("Vec<") or a == "String") and b == "i64":
                return f"({x}).repeat(usize::try_from({y}).unwrap_or(0))"
            if isinstance(node.op, ast.Mult) and (b.startswith("Vec<") or b == "String") and a == "i64":
                return f"({y}).repeat(usize::try_from({x}).unwrap_or(0))"
            ops = {ast.Add:"+", ast.Sub:"-", ast.Mult:"*", ast.Mod:"%", ast.FloorDiv:"/", ast.BitAnd:"&", ast.BitOr:"|", ast.BitXor:"^", ast.LShift:"<<", ast.RShift:">>"}
            for cls, token in ops.items():
                if isinstance(node.op, cls): return f"({x} {token} {y})"
        elif isinstance(node, ast.Compare):
            a, b = self.expr(node.left), self.expr(node.comparators[0])
            op = node.ops[0]
            left_type, right_type = self.infer_expr_type(node.left), self.infer_expr_type(node.comparators[0])
            if isinstance(op, (ast.Is, ast.IsNot)) and left_type.startswith("Option<") and right_type == "()":
                return f"({a}.is_none())" if isinstance(op, ast.Is) else f"({a}.is_some())"
            if isinstance(op, (ast.Is, ast.IsNot)) and right_type.startswith("Option<") and left_type == "()":
                return f"({b}.is_none())" if isinstance(op, ast.Is) else f"({b}.is_some())"
            if isinstance(op, (ast.In, ast.NotIn)):
                ct = self.infer_expr_type(node.comparators[0])
                method = "contains_key" if ct.startswith("__PyDict<") else "contains"
                found = f"{b}.{method}(&{a})"
                return f"(!{found})" if isinstance(op, ast.NotIn) else f"({found})"
            tokens = {ast.Eq:"==", ast.NotEq:"!=", ast.Lt:"<", ast.LtE:"<=", ast.Gt:">", ast.GtE:">=", ast.Is:"==", ast.IsNot:"!="}
            for cls, token in tokens.items():
                if isinstance(op, cls): return f"({a} {token} {b})"
        elif isinstance(node, ast.BoolOp):
            token = "&&" if isinstance(node.op, ast.And) else "||"
            return "(" + f" {token} ".join(self.expr(v) for v in node.values) + ")"
        elif isinstance(node, ast.IfExp):
            return f"(if {self.truth_expr(node.test)} {{ {self.expr(node.body)} }} else {{ {self.expr(node.orelse)} }})"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                receiver = self.expr(node.func.value)
                method = node.func.attr
                args = [self.expr(arg) for arg in node.args]
                if method == "lower": return f"({receiver}).to_lowercase()"
                if method == "upper": return f"({receiver}).to_uppercase()"
                if method in ("strip", "lstrip", "rstrip"):
                    rust_method = {"strip": "trim", "lstrip": "trim_start", "rstrip": "trim_end"}[method]
                    return f"({receiver}).{rust_method}().to_string()"
                if method in ("startswith", "endswith"):
                    rust_method = "starts_with" if method == "startswith" else "ends_with"
                    return f"({receiver}).{rust_method}({args[0]}.as_str())"
                if method == "replace": return f"({receiver}).replace({args[0]}.as_str(), {args[1]}.as_str())"
                if method == "copy": return f"({receiver}).clone()"
                if method == "contains":
                    if self.infer_expr_type(node.func.value) == "String": return f"({receiver}).contains({args[0]}.as_str())"
                    return f"({receiver}).contains(&{args[0]})"
                receiver_type = self.infer_expr_type(node.func.value)
                if receiver_type.startswith("Vec<"):
                    if method == "pop":
                        if args: return f"({receiver}).remove(({args[0]}) as usize)"
                        return f"({receiver}).pop().expect(\"pop from empty list\")"
                    if method == "count": return f"(({receiver}).iter().filter(|item| *item == &{args[0]}).count() as i64)"
                    if method == "index": return f"(({receiver}).iter().position(|item| item == &{args[0]}).expect(\"value is not in list\") as i64)"
                if receiver_type.startswith("__PyDict<"):
                    if method == "copy": return f"({receiver}).clone()"
                    if method == "get":
                        lookup = f"({receiver}).get(&{args[0]}).cloned()"
                        return lookup if len(args) == 1 else f"{lookup}.unwrap_or({args[1]})"
                    if method == "pop":
                        lookup = f"({receiver}).remove(&{args[0]})"
                        return f"{lookup}.expect(\"missing dictionary key\")" if len(args) == 1 else f"{lookup}.unwrap_or({args[1]})"
                    if method == "keys": return f"({receiver}).keys().cloned().collect::<Vec<_>>()"
                    if method == "values": return f"({receiver}).values().cloned().collect::<Vec<_>>()"
                    if method == "items": return f"({receiver}).iter().map(|(k, v)| (k.clone(), v.clone())).collect::<Vec<_>>()"
                if receiver_type.startswith("Option<"):
                    if method == "is_some": return f"({receiver}).is_some()"
                    if method == "is_none": return f"({receiver}).is_none()"
                    if method == "unwrap": return f"({receiver}).expect(\"called unwrap() on None\")"
                    if method == "unwrap_or": return f"({receiver}).unwrap_or({args[0]})"
                _unsupported(node, f"method {method!r} is not supported in expression position")
            if isinstance(node.func, ast.Name) and node.func.id in self.function_signatures:
                bound = self._resolved_call_arguments(node, node.func.id)
                expected = self.function_signatures[node.func.id][0]
                values = []
                names = [arg.id for arg, typ in zip(bound, expected)
                         if self._is_container_type(typ) and isinstance(arg, ast.Name)]
                if len(names) != len(set(names)):
                    _unsupported(node, "passing the same mutable container more than once to a function is unsupported")
                for arg, target_type in zip(bound, expected):
                    values.append(self._call_argument_expr(arg, target_type))
                return f"{_ident(node.func.id)}(" + ", ".join(values) + ")"
            name = node.func.id
            if name == "input":
                self.uses_input = True
                prompt = self.expr(node.args[0]) if node.args else "String::new()"
                return f"__py_input({prompt})"
            if name in ("min", "max"):
                if len(node.args) == 1:
                    value = self.expr(node.args[0])
                    return f"(*({value}).iter().{name}().expect(\"{name}() arg is an empty sequence\"))"
                op = "<" if name == "min" else ">"
                result = self.expr(node.args[0])
                for arg_node in node.args[1:]:
                    other = self.expr(arg_node)
                    result = f"(if {result} {op} {other} {{ {result} }} else {{ {other} }})"
                return result
            if name == "abs": return f"({self.expr(node.args[0])}).abs()"
            if name == "pow":
                first, second = node.args
                if self.infer_expr_type(node) == "i64": return f"({self.expr(first)} as i64).pow(({self.expr(second)}) as u32)"
                return f"({self.expr(first)} as f64).powf({self.expr(second)} as f64)"
            if name == "sum":
                coll = self.expr(node.args[0]); item_type = self.infer_expr_type(node.args[0])[4:-1]
                start = self.expr(node.args[1]) if len(node.args) == 2 else ("0i64" if item_type == "i64" else "0.0f64")
                return f"({coll}).iter().copied().fold({start}, |a, b| a + b)"
            arg = node.args[0]
            value, typ = self.expr(arg), self.infer_expr_type(arg)
            if name == "int":
                if typ == "String": return f"__py_int({value})"
                if typ == "f64": return f"({value} as i64)"
                if typ == "bool": return f"(if {value} {{ 1i64 }} else {{ 0i64 }})"
                return value
            if name == "float":
                if typ == "String": return f"__py_float({value})"
                if typ == "bool": return f"(if {value} {{ 1.0f64 }} else {{ 0.0f64 }})"
                return f"({value} as f64)"
            if name == "str":
                if typ == "String": return value
                if typ == "bool": return f"(if {value} {{ String::from(\"True\") }} else {{ String::from(\"False\") }})"
                return f"format!(\"{{}}\", {value})"
            if name == "bool":
                if typ == "bool": return value
                if typ == "String" or typ == "Vec<u8>" or typ.startswith(("Vec<", "std::collections::", "__PyDict<")): return f"(!{value}.is_empty())"
                if typ == "i64": return f"({value} != 0)"
                return f"({value} != 0.0)"
            if name == "len":
                if typ == "String": return f"({value}.chars().count() as i64)"
                if typ.startswith("("):
                    count = len(arg.elts) if isinstance(arg, ast.Tuple) else len(typ[1:-1].split(", "))
                    return f"({count}i64)"
                return f"({value}.len() as i64)"
            if name == "ord": return f"({value}.chars().next().expect(\"ord expects one character\") as i64)"
            if name == "chr": return f"String::from(char::from_u32(({value}) as u32).expect(\"chr out of range\"))"
        _unsupported(node, f"expression {type(node).__name__} is not supported")

    def _always_returns(self, node):
        if isinstance(node, ast.Return):
            return True
        if isinstance(node, ast.If):
            return bool(node.orelse) and self._always_returns_block(node.body) and self._always_returns_block(node.orelse)
        return False

    def _always_returns_block(self, statements):
        return bool(statements) and self._always_returns(statements[-1])

    def emit_function(self, node):
        if node.decorator_list:
            _unsupported(node, "decorators are not supported")
        args = node.args
        if args.vararg or args.kwarg or args.kwonlyargs or args.kw_defaults or args.posonlyargs:
            _unsupported(node, "only regular positional parameters (optionally with trailing defaults) are supported")
        self.env = {}
        params = []
        inferred_params, inferred_return = self.function_signatures[node.name]
        self.container_parameters = {arg.arg for arg, typ in zip(args.args, inferred_params) if self._is_container_type(typ)}
        for index, arg in enumerate(args.args):
            typ = self.annotation_type(arg.annotation) if arg.annotation is not None else inferred_params[index]
            self.env[arg.arg] = typ
            params.append(f"{_ident(arg.arg)}: &mut {typ}" if self._is_container_type(typ) else f"{_ident(arg.arg)}: {typ}")
        return_type = self.annotation_type(node.returns) if node.returns is not None else inferred_return
        if return_type != "()" and (not node.body or not self._always_returns(node.body[-1])):
            _unsupported(node, "a non-None function must end with a return statement on every control-flow path")
        self.write(f"pub fn {_ident(node.name)}({', '.join(params)}) -> {return_type} {{")
        self.indent += 1
        for index, statement in enumerate(node.body):
            self._try_following_loads = {
                item.id
                for later in node.body[index + 1:]
                for item in ast.walk(later)
                if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Load)
            }
            self.emit_statement(statement, return_type)
        self._try_following_loads = set()
        self.indent -= 1
        self.write("}")
        self.write()

    def _emit_raise(self, node):
        if node.cause is not None:
            _unsupported(node, "raise ... from ... is not supported yet")
        if node.exc is None:
            _unsupported(node, "bare raise requires an active exception context")
        exc = node.exc
        if not isinstance(exc, ast.Call) or not isinstance(exc.func, ast.Name):
            _unsupported(node, "raise expects an exception constructor such as ValueError(\"message\")")
        kind = exc.func.id
        allowed = {"BaseException", "Exception", "RuntimeError", "ValueError", "TypeError", "IndexError", "KeyError", "ZeroDivisionError", "AssertionError", "NotImplementedError", "EOFError", "OSError"}
        if kind not in allowed or len(exc.args) > 1 or exc.keywords:
            _unsupported(node, f"exception constructor {kind!r} is unsupported")
        message = self.expr(exc.args[0]) if exc.args else f'String::from("{kind}")'
        if exc.args and self.infer_expr_type(exc.args[0]) != "String":
            _unsupported(node, "exception messages must be strings")
        self.write(f"std::panic::panic_any(__PyException {{ kind: \"{kind}\", message: {message} }});")

    def _emit_try(self, node, return_type):
        if not node.handlers:
            _unsupported(node, "try requires at least one except handler")
        protected_blocks = list(node.body) + list(node.orelse) + list(node.finalbody)
        for handler in node.handlers:
            protected_blocks.extend(handler.body)
        if any(isinstance(stmt, (ast.Return, ast.Break, ast.Continue))
               for stmt in ast.walk(ast.Module(body=protected_blocks, type_ignores=[]))):
            _unsupported(node, "return/break/continue inside try/except/else/finally is not supported by this Rust lowering")
        # Variables declared inside a closure cannot escape its scope. Existing variables
        # can be mutated safely through AssertUnwindSafe.
        known = set(self.env)
        introduced = set()
        for stmt in ast.walk(ast.Module(body=node.body, type_ignores=[])):
            if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                for target in targets:
                    if isinstance(target, ast.Name) and target.id not in known:
                        introduced.add(target.id)
        # A binding local to the protected closure is safe when it is not used
        # after the try statement. Reject only names that would escape it.
        # The caller supplies sibling statements through this temporary set.
        used_after = getattr(self, "_try_following_loads", set())
        escaping = introduced & used_after
        if escaping:
            name = sorted(escaping)[0]
            _unsupported(node, f"variable {name!r} is created inside try and used afterwards; declare variables before the try block")
        self.try_counter = getattr(self, "try_counter", 0) + 1
        tag = self.try_counter
        caught = f"__py_caught_{tag}"
        payload = f"__py_payload_{tag}"
        pending = f"__py_pending_{tag}"
        self.write(f"let mut {pending}: Option<Box<dyn std::any::Any + Send>> = None;")
        self.write(f"let {caught} = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {{")
        self.indent += 1
        for stmt in node.body:
            self.emit_statement(stmt, return_type)
        self.indent -= 1
        self.write("}));")
        self.write(f"match {caught} {{")
        self.indent += 1
        self.write("Ok(()) => {")
        self.indent += 1
        for stmt in node.orelse:
            self.emit_statement(stmt, return_type)
        self.indent -= 1
        self.write("}")
        self.write(f"Err({payload}) => {{")
        self.indent += 1
        self.write("let mut __py_handled = false;")
        for handler in node.handlers:
            if handler.type is None:
                handler_kind = "bare"
                kind = None
            elif isinstance(handler.type, ast.Name):
                kind = handler.type.id
                if kind not in {"BaseException", "Exception", "RuntimeError", "ValueError", "TypeError", "IndexError", "KeyError", "ZeroDivisionError", "AssertionError", "NotImplementedError", "EOFError", "OSError"}:
                    _unsupported(handler.type, f"except type {kind!r} is unsupported")
                handler_kind = "catch_all" if kind == "BaseException" else "typed"
            else:
                _unsupported(handler.type, "except supports one named exception type")

            self.write("if !__py_handled {")
            self.indent += 1
            if handler_kind == "bare" or handler_kind == "catch_all":
                # A bare except / BaseException handler also catches Rust panic
                # payloads that are not our structured Python exception type.
                if handler.name:
                    self.write(f"let __py_message = {payload}.downcast_ref::<__PyException>().map(|e| e.message.clone()).unwrap_or_else(|| String::from(\"Rust panic\"));")
                    self.env[handler.name] = "String"
                    self.write(f"let {_ident(handler.name)} = __py_message;")
                for stmt in handler.body:
                    self.emit_statement(stmt, return_type)
                if handler.name:
                    self.env.pop(handler.name, None)
                self.write("__py_handled = true;")
            else:
                self.write(f"if let Some(__py_exc) = {payload}.downcast_ref::<__PyException>() {{")
                self.indent += 1
                condition = "true" if kind == "Exception" else f'__py_exc.kind == \"{kind}\"'
                self.write(f"if {condition} {{")
                self.indent += 1
                if handler.name:
                    self.env[handler.name] = "String"
                    self.write(f"let {_ident(handler.name)} = __py_exc.message.clone();")
                for stmt in handler.body:
                    self.emit_statement(stmt, return_type)
                if handler.name:
                    self.env.pop(handler.name, None)
                self.write("__py_handled = true;")
                self.indent -= 1
                self.write("}")
                self.indent -= 1
                self.write("}")
            self.indent -= 1
            self.write("}")
        self.write(f"if !__py_handled {{ {pending} = Some({payload}); }}")
        self.indent -= 1
        self.write("}")
        self.indent -= 1
        self.write("}")
        for stmt in node.finalbody:
            self.emit_statement(stmt, return_type)
        self.write(f"if let Some(__py_unhandled) = {pending} {{ std::panic::resume_unwind(__py_unhandled); }}")

    def emit_statement(self, node, return_type):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            return  # function docstring
        if isinstance(node, ast.Return):
            if node.value is None:
                if return_type != "()":
                    _unsupported(node, "bare return is only valid for a function annotated -> None")
                self.write("return;")
            else:
                if isinstance(node.value, ast.Name) and node.value.id in self.container_parameters:
                    _unsupported(node, "returning a mutable container parameter is unsupported; return a copy explicitly")
                actual = self.infer_expr_type(node.value, expected=return_type)
                if not self._type_compatible(actual, return_type):
                    _unsupported(node, f"return type {actual} does not match declared type {return_type}")
                value = self.expr(node.value, expected=return_type)
                if actual == "i64" and return_type == "f64":
                    value = f"({value}) as f64"
                self.write(f"return {value};")
            return
        if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            name = node.target.id
            if name not in self.env:
                _unsupported(node, f"augmented assignment to unknown variable {name!r}")
            op_map = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Mod: "%"}
            token = next((v for k, v in op_map.items() if isinstance(node.op, k)), None)
            if token is None: _unsupported(node, "augmented operator is not supported")
            rhs_type = self.infer_expr_type(node.value)
            if rhs_type != self.env[name] and not ({rhs_type, self.env[name]} <= {"i64", "f64"}):
                _unsupported(node, f"cannot apply augmented assignment to {self.env[name]} and {rhs_type}")
            self.write(f"{_ident(name)} {token}= {self.expr(node.value)};")
            return
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            name = node.target.id
            typ = self.annotation_type(node.annotation)
            actual = self.infer_expr_type(node.value, expected=typ)
            if not self._type_compatible(actual, typ):
                _unsupported(node, f"cannot initialize {typ} local with {actual}")
            value = self.expr(node.value, expected=typ)
            if actual == "i64" and typ == "f64":
                value = f"({value}) as f64"
            self.env[name] = typ
            self.write(f"let mut {_ident(name)}: {typ} = {value};")
            return
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], (ast.Tuple, ast.List)):
            target = node.targets[0]
            if not isinstance(node.value, ast.Tuple) or len(target.elts) != len(node.value.elts):
                _unsupported(node, "tuple unpacking requires a tuple literal with the same number of targets")
            names = []
            types = []
            for lhs, rhs in zip(target.elts, node.value.elts):
                if not isinstance(lhs, ast.Name): _unsupported(lhs, "unpacking targets must be simple names")
                names.append(_ident(lhs.id)); types.append(self.infer_expr_type(rhs)); self.env[lhs.id] = types[-1]
            self.write(f"let ({', '.join(names)}) = {self.expr(node.value)};")
            return
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Subscript):
            target = node.targets[0]
            target_type = self.infer_expr_type(target.value)
            if target_type.startswith("__PyDict<"):
                key_type, value_type = self._dict_types(target_type)
                if self.infer_expr_type(target.slice) != key_type: _unsupported(target.slice, "dictionary key type mismatch")
                if self.infer_expr_type(node.value, expected=value_type) != value_type: _unsupported(node.value, "dictionary value type mismatch")
                self.write(f"{self.expr(target.value)}.insert({self.expr(target.slice)}, {self.expr(node.value, expected=value_type)});")
                return
            if target_type.startswith("Vec<"):
                item_type = target_type[4:-1]
                if self.infer_expr_type(node.value, expected=item_type) != item_type:
                    _unsupported(node.value, f"list element assignment expects {item_type}")
                if not isinstance(target.value, ast.Name):
                    _unsupported(target, "indexed list assignment requires a named list target")
                idx = self.expr(target.slice)
                vector = self.expr(target.value)
                self.write(f"{{ let __py_len = {vector}.len() as i64; let __py_raw = ({idx}) as i64; let __py_i = if __py_raw < 0 {{ __py_len + __py_raw }} else {{ __py_raw }}; *{vector}.get_mut(__py_i as usize).expect(\"list assignment index out of range\") = {self.expr(node.value, expected=item_type)}; }}")
                return
            _unsupported(node, "indexed assignment requires a list or dictionary")
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            typ = self.infer_expr_type(node.value)
            value = self.expr(node.value, expected=typ)
            if name in self.env:
                if self.env[name] != typ:
                    _unsupported(node, f"cannot reassign {name!r} from {self.env[name]} to {typ}")
                self.write(f"{_ident(name)} = {value};")
            else:
                self.env[name] = typ
                self.write(f"let mut {_ident(name)}: {typ} = {value};")
            return
        if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            name = node.target.id
            if name not in self.env:
                _unsupported(node, f"augmented assignment to unknown variable {name!r}")
            op_map = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Mod: "%"}
            token = next((v for k, v in op_map.items() if isinstance(node.op, k)), None)
            if token is None: _unsupported(node, "augmented operator is not supported")
            rhs_type = self.infer_expr_type(node.value)
            if rhs_type != self.env[name] and not ({rhs_type, self.env[name]} <= {"i64", "f64"}):
                _unsupported(node, f"cannot apply augmented assignment to {self.env[name]} and {rhs_type}")
            self.write(f"{_ident(name)} {token}= {self.expr(node.value)};")
            return
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            name = node.target.id
            typ = self.annotation_type(node.annotation)
            actual = self.infer_expr_type(node.value)
            if typ != actual:
                _unsupported(node, f"annotated local expects {typ}, got {actual}")
            self.env[name] = typ
            self.write(f"let mut {_ident(name)}: {typ} = {self.expr(node.value)};")
            return
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == "print":
            call = node.value
            allowed = {"sep", "end", "flush"}
            if any(keyword.arg not in allowed for keyword in call.keywords):
                _unsupported(call, "print() supports positional values and sep=, end=, flush=")
            sep = 'String::from(" ")'
            end = 'String::from("\\n")'
            flush = "false"
            for keyword in call.keywords:
                if keyword.arg in ("sep", "end"):
                    if self.infer_expr_type(keyword.value) != "String":
                        _unsupported(keyword.value, f"print {keyword.arg}= must be a string")
                    if keyword.arg == "sep": sep = self.expr(keyword.value)
                    else: end = self.expr(keyword.value)
                elif keyword.arg == "flush":
                    if self.infer_expr_type(keyword.value) != "bool": _unsupported(keyword.value, "print flush= must be bool")
                    flush = self.expr(keyword.value)
            if not call.args:
                self.write(f"print!(\"{{}}\", {end});")
            else:
                values = []
                for arg in call.args:
                    typ = self.infer_expr_type(arg)
                    if typ == "()":
                        values.append('String::from("None")')
                    elif typ == "bool":
                        values.append(f'(if {self.expr(arg)} {{ String::from("True") }} else {{ String::from("False") }})')
                    else:
                        formatter = "format!(\"{{}}\", {value})" if typ in ("String", "i64", "f64") else "format!(\"{{:?}}\", {value})"
                        values.append(formatter.format(value=self.expr(arg)))
                self.write("{")
                self.indent += 1
                self.write(f"let __py_print_values: Vec<String> = vec![{', '.join(values)}];")
                self.write(f"print!(\"{{}}{{}}\", __py_print_values.join(&{sep}), {end});")
                self.write(f"if {flush} {{ use std::io::Write; let _ = std::io::stdout().flush(); }}")
                self.indent -= 1
                self.write("}")
                return
            self.write(f"if {flush} {{ use std::io::Write; let _ = std::io::stdout().flush(); }}")
            return
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id in self.function_signatures:
            self.write(self.expr(node.value) + ";")
            return
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute):
            call = node.value
            receiver_type = self.infer_expr_type(call.func.value)
            receiver = self.expr(call.func.value)
            method = call.func.attr
            args = ", ".join(self.expr(arg) for arg in call.args)
            if method == "append" and receiver_type.startswith("Vec<") and len(call.args) == 1:
                item_type = receiver_type[4:-1]
                if self.infer_expr_type(call.args[0], expected=item_type) != item_type:
                    _unsupported(call.args[0], f"list.append() expects {item_type}")
                self.write(f"{receiver}.push({args});")
                return
            if method == "extend" and receiver_type.startswith("Vec<") and len(call.args) == 1:
                if self.infer_expr_type(call.args[0]) != receiver_type:
                    _unsupported(call.args[0], "list.extend() expects a list with the same element type")
                self.write(f"{receiver}.extend({self.expr(call.args[0])}.iter().cloned());")
                return
            if method == "insert" and receiver_type.startswith("Vec<") and len(call.args) == 2:
                item_type = receiver_type[4:-1]
                if self.infer_expr_type(call.args[0]) != "i64" or self.infer_expr_type(call.args[1], expected=item_type) != item_type:
                    _unsupported(node, "list.insert() expects an integer index and a matching element")
                self.write(f"{receiver}.insert(({self.expr(call.args[0])}) as usize, {self.expr(call.args[1])});")
                return
            if method == "remove" and receiver_type.startswith("Vec<") and len(call.args) == 1:
                item_type = receiver_type[4:-1]
                if self.infer_expr_type(call.args[0]) != item_type:
                    _unsupported(call.args[0], f"list.remove() expects a value of type {item_type}")
                self.write(f"if let Some(__py_i) = {receiver}.iter().position(|item| item == &{self.expr(call.args[0])}) {{ {receiver}.remove(__py_i); }} else {{ std::panic::panic_any(__PyException {{ kind: \"ValueError\", message: String::from(\"list.remove(x): x not in list\") }}); }}")
                return
            if method == "pop" and receiver_type.startswith("Vec<") and len(call.args) <= 1:
                if call.args:
                    if self.infer_expr_type(call.args[0]) != "i64": _unsupported(call.args[0], "list.pop() index must be an integer")
                    self.write(f"{receiver}.remove(({self.expr(call.args[0])}) as usize);")
                else:
                    self.write(f"{receiver}.pop().expect(\"pop from empty list\");")
                return
            if method in ("reverse", "sort") and receiver_type.startswith("Vec<") and not call.args:
                if method == "sort" and receiver_type[4:-1] not in ("i64", "String", "bool"):
                    _unsupported(node, "list.sort() is supported for int, str, and bool elements")
                self.write(f"{receiver}.{method}();")
                return
            if method == "clear" and (receiver_type.startswith("Vec<") or receiver_type.startswith(("std::collections::", "__PyDict<"))) and not call.args:
                self.write(f"{receiver}.clear();")
                return
            if method == "add" and receiver_type.startswith("std::collections::HashSet<") and len(call.args) == 1:
                self.write(f"{receiver}.insert({args});")
                return
            if method == "insert" and receiver_type.startswith("__PyDict<") and len(call.args) == 2:
                key_type, value_type = self._dict_types(receiver_type)
                if self.infer_expr_type(call.args[0]) != key_type or self.infer_expr_type(call.args[1], expected=value_type) != value_type:
                    _unsupported(node, "dictionary.insert() key or value type mismatch")
                self.write(f"{receiver}.insert({args});")
                return
            if method == "update" and receiver_type.startswith("__PyDict<") and len(call.args) == 1:
                if self.infer_expr_type(call.args[0]) != receiver_type:
                    _unsupported(node, "dict.update() expects a dictionary with matching key/value types")
                self.write(f"for (__py_k, __py_v) in {self.expr(call.args[0])}.iter() {{ {receiver}.insert(__py_k.clone(), __py_v.clone()); }}")
                return
            if method == "pop" and receiver_type.startswith("__PyDict<") and 1 <= len(call.args) <= 2:
                key_type, value_type = self._dict_types(receiver_type)
                if self.infer_expr_type(call.args[0]) != key_type:
                    _unsupported(call.args[0], "dict.pop() key type mismatch")
                if len(call.args) == 2:
                    if self.infer_expr_type(call.args[1], expected=value_type) != value_type:
                        _unsupported(call.args[1], "dict.pop() default type mismatch")
                    self.write(f"{receiver}.remove(&{self.expr(call.args[0])}).unwrap_or({self.expr(call.args[1])});")
                else:
                    self.write(f"{receiver}.remove(&{self.expr(call.args[0])}).expect(\"missing dictionary key\");")
                return
            _unsupported(node, f"method {method!r} is not supported for {receiver_type}")
        if isinstance(node, ast.For) and isinstance(node.target, ast.Name) and isinstance(node.iter, ast.Call) and isinstance(node.iter.func, ast.Name) and node.iter.func.id == "range" and 1 <= len(node.iter.args) <= 3:
            if node.iter.keywords:
                _unsupported(node, "range keyword arguments are not supported")
            args = node.iter.args
            if len(args) == 1:
                start, stop, step = "0", self.expr(args[0]), "1"
            else:
                start, stop = self.expr(args[0]), self.expr(args[1])
                step = self.expr(args[2]) if len(args) == 3 else "1"
            name = node.target.id
            self.env[name] = "i64"
            self.range_counter = getattr(self, "range_counter", 0) + 1
            suffix = self.range_counter
            if step == "1":
                self.write(f"for {_ident(name)} in ({start})..({stop}) {{")
            else:
                start_name, stop_name, step_name = f"__range_start_{suffix}", f"__range_stop_{suffix}", f"__range_step_{suffix}"
                self.write(f"let {start_name}: i64 = ({start}) as i64;")
                self.write(f"let {stop_name}: i64 = ({stop}) as i64;")
                self.write(f"let {step_name}: i64 = ({step}) as i64;")
                self.write(f"assert!({step_name} != 0, \"range() arg 3 must not be zero\");")
                self.write(f"for {_ident(name)} in std::iter::successors(if ({step_name} > 0 && {start_name} < {stop_name}) || ({step_name} < 0 && {start_name} > {stop_name}) {{ Some({start_name}) }} else {{ None }}, move |&current| {{ let next = current + {step_name}; if ({step_name} > 0 && next < {stop_name}) || ({step_name} < 0 && next > {stop_name}) {{ Some(next) }} else {{ None }} }}) {{")
            self.indent += 1
            for statement in node.body:
                self.emit_statement(statement, return_type)
            self.indent -= 1
            self.write("}")
            del self.env[name]
            return
        if isinstance(node, ast.For) and isinstance(node.target, ast.Name):
            if node.orelse:
                _unsupported(node, "for-else is not supported")
            iterable_type = self.infer_expr_type(node.iter)
            if iterable_type.startswith("Vec<"):
                item_type = iterable_type[4:-1]
                iterator = f"{self.expr(node.iter)}.iter().cloned()"
            elif iterable_type == "String":
                item_type = "String"
                iterator = f"{self.expr(node.iter)}.chars().map(|c| c.to_string())"
            elif iterable_type.startswith("std::collections::HashSet<"):
                item_type = iterable_type[len("std::collections::HashSet<"):-1]
                iterator = f"{self.expr(node.iter)}.iter().cloned()"
            elif iterable_type.startswith("__PyDict<"):
                item_type = self._dict_types(iterable_type)[0]
                iterator = f"{self.expr(node.iter)}.keys().cloned()"
            else:
                _unsupported(node, f"iteration is not supported for {iterable_type}")
            name = node.target.id
            self.env[name] = item_type
            self.write(f"for {_ident(name)} in {iterator} {{")
            self.indent += 1
            for statement in node.body:
                self.emit_statement(statement, return_type)
            self.indent -= 1
            self.write("}")
            del self.env[name]
            return
        if isinstance(node, ast.While):
            self.write(f"while {self.truth_expr(node.test)} {{")
            self.indent += 1
            for statement in node.body:
                self.emit_statement(statement, return_type)
            self.indent -= 1
            self.write("}")
            return
        if isinstance(node, ast.If):
            branches = [(node.test, node.body)] + [(test, body) for test, body in node.orelse if isinstance(test, ast.expr)] if False else None
            self.write(f"if {self.truth_expr(node.test)} {{")
            self.indent += 1
            for statement in node.body:
                self.emit_statement(statement, return_type)
            self.indent -= 1
            if node.orelse:
                self.write("} else {")
                self.indent += 1
                for statement in node.orelse:
                    self.emit_statement(statement, return_type)
                self.indent -= 1
            self.write("}")
            return
        if isinstance(node, ast.Break):
            self.write("break;")
            return
        if isinstance(node, ast.Continue):
            self.write("continue;")
            return
        if isinstance(node, ast.Pass):
            self.write("();")
            return
        if isinstance(node, ast.Raise):
            self._emit_raise(node)
            return
        if isinstance(node, ast.Try):
            self._emit_try(node, return_type)
            return
        if isinstance(node, ast.Assert):
            condition = self.truth_expr(node.test)
            message = self.expr(node.msg) if node.msg is not None else 'String::from("assertion failed")'
            if node.msg is not None and self.infer_expr_type(node.msg) != "String":
                _unsupported(node.msg, "assert message must be a string")
            self.write(f"if !({condition}) {{ std::panic::panic_any(__PyException {{ kind: \"AssertionError\", message: {message} }}); }}")
            return
        _unsupported(node, f"statement {type(node).__name__} is not supported")

    @staticmethod
    def infer_constant_type(node):
        value = node.value
        if isinstance(value, bool): return "bool"
        if isinstance(value, int): return "i64"
        if isinstance(value, float): return "f64"
        if isinstance(value, str): return "&'static str"
        _unsupported(node, "unsupported module constant")

    def _infer_functions(self, module):
        functions = {n.name: n for n in module.body if isinstance(n, ast.FunctionDef)}
        self.function_nodes = functions
        self.function_param_names = {name: [arg.arg for arg in fn.args.args] for name, fn in functions.items()}
        self.function_defaults = {}
        for name, fn in functions.items():
            params = fn.args.args
            required = len(params) - len(fn.args.defaults)
            defaults = [None] * required + list(fn.args.defaults)
            self.function_defaults[name] = defaults
            for index, default in enumerate(defaults):
                if default is not None and not self._is_literal_default(default):
                    _unsupported(default, "function defaults must be literal values (or literal containers)")
        self.module_name_types = {}
        for stmt in module.body:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                typ = self._shallow_type(stmt.value)
                if typ: self.module_name_types[stmt.targets[0].id] = typ
        for stmt in ast.walk(module):
            if isinstance(stmt, ast.For) and isinstance(stmt.target, ast.Name):
                if isinstance(stmt.iter, ast.Call) and isinstance(stmt.iter.func, ast.Name) and stmt.iter.func.id == "range":
                    self.module_name_types[stmt.target.id] = "i64"
                else:
                    it = self._shallow_type(stmt.iter)
                    if it and it.startswith("Vec<"):
                        self.module_name_types[stmt.target.id] = it[4:-1]
        calls = {name: [[] for _ in fn.args.args] for name, fn in functions.items()}
        # Infer parameter types from all direct call sites first.
        for call in (n for n in ast.walk(module) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in functions):
            fn = functions[call.func.id]
            bound = self._bind_call_arguments(call, fn, allow_missing_defaults=True)
            for i, arg in bound.items():
                typ = self._shallow_type(arg)
                if typ: calls[call.func.id][i].append(typ)
        signatures = {}
        for name, fn in functions.items():
            params = []
            for i, arg in enumerate(fn.args.args):
                if arg.annotation is not None:
                    typ = self.annotation_type(arg.annotation)
                else:
                    candidates = calls[name][i]
                    typ = candidates[0] if candidates and all(x == candidates[0] for x in candidates) else None
                    default = self.function_defaults[name][i]
                    if typ is None and default is not None:
                        typ = self._shallow_type(default)
                    if typ is None:
                        typ = self._infer_parameter_from_body(fn, arg.arg)
                    if typ is None:
                        _unsupported(arg, f"cannot infer parameter {arg.arg!r}; add a type annotation or call the function with a statically typed value")
                default = self.function_defaults[name][i]
                if default is not None:
                    actual = self.infer_expr_type(default, expected=typ)
                    if not self._type_compatible(actual, typ):
                        _unsupported(default, f"default for {arg.arg!r} has type {actual}, expected {typ}")
                params.append(typ)
            ret = self.annotation_type(fn.returns) if fn.returns is not None else self._infer_return_type(fn, dict(zip([a.arg for a in fn.args.args], params)))
            signatures[name] = (params, ret)
        self.function_signatures = signatures

    def _is_literal_default(self, node):
        if isinstance(node, ast.Constant):
            return node.value is None or isinstance(node.value, (bool, int, float, str, bytes))
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            return all(self._is_literal_default(item) for item in node.elts)
        if isinstance(node, ast.Dict):
            return all(key is not None and self._is_literal_default(key) and self._is_literal_default(value)
                       for key, value in zip(node.keys, node.values))
        return False

    def _bind_call_arguments(self, call, fn, allow_missing_defaults=False):
        params = fn.args.args
        names = [arg.arg for arg in params]
        required = len(params) - len(fn.args.defaults)
        bound = {}
        if len(call.args) > len(params):
            _unsupported(call, f"{fn.name}() takes at most {len(params)} argument(s)")
        for index, value in enumerate(call.args):
            bound[index] = value
        for keyword in call.keywords:
            if keyword.arg is None:
                _unsupported(keyword, "expanded **kwargs calls are not supported")
            if keyword.arg not in names:
                _unsupported(keyword, f"{fn.name}() got an unexpected keyword argument {keyword.arg!r}")
            index = names.index(keyword.arg)
            if index in bound:
                _unsupported(keyword, f"{fn.name}() got multiple values for argument {keyword.arg!r}")
            bound[index] = keyword.value
        missing = [index for index in range(required) if index not in bound]
        if missing or (not allow_missing_defaults and len(bound) < len(params)):
            _unsupported(call, f"{fn.name}() missing required argument(s)")
        return bound

    def _resolved_call_arguments(self, call, name):
        fn = self.function_nodes[name]
        bound = self._bind_call_arguments(call, fn, allow_missing_defaults=True)
        defaults = self.function_defaults[name]
        return [bound.get(index, defaults[index]) for index in range(len(fn.args.args))]

    def _shallow_type(self, node):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool): return "bool"
            if isinstance(node.value, int): return "i64"
            if isinstance(node.value, float): return "f64"
            if isinstance(node.value, str): return "String"
        if isinstance(node, ast.UnaryOp):
            return self._shallow_type(node.operand)
        if isinstance(node, ast.List) and node.elts:
            types = [self._shallow_type(x) for x in node.elts]
            if types[0] and all(t == types[0] for t in types): return f"Vec<{types[0]}>"
            return None
        if isinstance(node, ast.Name):
            return self.env.get(node.id) or self.globals.get(node.id) or getattr(self, "module_name_types", {}).get(node.id)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "range": return "Vec<i64>"
        if isinstance(node, ast.BinOp):
            a, b = self._shallow_type(node.left), self._shallow_type(node.right)
            if a == b: return a
            if {a, b} <= {"i64", "f64"}: return "f64"
        return None

    def _infer_parameter_from_body(self, fn, name):
        numeric = False
        string = False
        for n in ast.walk(fn):
            if isinstance(n, ast.Compare):
                operands = [n.left, *n.comparators]
                if any(isinstance(x, ast.Name) and x.id == name for x in operands):
                    if any(isinstance(x, ast.Constant) and isinstance(x.value, (int, float)) and not isinstance(x.value, bool) for x in operands): numeric = True
                    if any(isinstance(x, ast.Constant) and isinstance(x.value, str) for x in operands): string = True
            if isinstance(n, ast.BinOp) and any(isinstance(x, ast.Name) and x.id == name for x in (n.left, n.right)):
                other = n.right if isinstance(n.left, ast.Name) and n.left.id == name else n.left
                if isinstance(other, ast.Constant) and isinstance(other.value, (int, float)): numeric = True
                elif isinstance(other, ast.Constant) and isinstance(other.value, str): string = True
        if numeric and not string: return "i64"
        if string and not numeric: return "String"
        return None

    def _infer_return_type(self, fn, params):
        returns = [n for n in ast.walk(fn) if isinstance(n, ast.Return) and n.value is not None]
        if not returns: return "()"
        old = self.env
        self.env = dict(params)
        types = []
        try:
            for ret in returns:
                types.append(self.infer_expr_type(ret.value))
        except RustTranspileError:
            _unsupported(fn, f"cannot infer return type of function {fn.name!r}; add a return annotation")
        finally:
            self.env = old
        if all(t == types[0] for t in types): return types[0]
        if set(types) <= {"i64", "f64"}: return "f64"
        _unsupported(fn, f"function {fn.name!r} has incompatible return types: {', '.join(types)}")

    def _prepare_empty_lists(self, module):
        self.empty_list_types = {}
        assignments = {n.targets[0].id: n.value for n in ast.walk(module) if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and isinstance(n.value, ast.List) and not n.value.elts}
        for name, literal in assignments.items():
            element_types = []
            for call in (n for n in ast.walk(module) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "append" and isinstance(n.func.value, ast.Name) and n.func.value.id == name and len(n.args) == 1):
                typ = self._shallow_type(call.args[0])
                if typ: element_types.append(typ)
            if element_types and all(t == element_types[0] for t in element_types):
                self.empty_list_types[id(literal)] = element_types[0]

    def _prepare_empty_dicts(self, module):
        self.empty_dict_types = {}
        assignments = {
            n.targets[0].id: n.value for n in ast.walk(module)
            if isinstance(n, ast.Assign) and len(n.targets) == 1
            and isinstance(n.targets[0], ast.Name) and isinstance(n.value, ast.Dict)
            and not n.value.keys
        }
        stores = [n for n in ast.walk(module) if isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store) and isinstance(n.value, ast.Name)]
        for name, literal in assignments.items():
            pairs = []
            for target in stores:
                parent_assignment = next((n for n in ast.walk(module) if isinstance(n, ast.Assign) and target in n.targets), None)
                if target.value.id != name or parent_assignment is None: continue
                key_type = self._shallow_type(target.slice)
                value_type = self._shallow_type(parent_assignment.value)
                if key_type and value_type: pairs.append((key_type, value_type))
            if pairs and all(pair == pairs[0] for pair in pairs):
                self.empty_dict_types[id(literal)] = pairs[0]

    def emit(self, source, filename="<string>"):
        try:
            module = ast.parse(source, filename=filename)
        except SyntaxError as exc:
            raise RustTranspileError(f"cannot parse {filename}: {exc}") from exc
        self.write("// Generated by Py2Rust standalone compiler.")
        self.write("// Supported subset only; this is not a complete Python implementation.")
        self.write("#![allow(dead_code)]")
        self.write("#![allow(unused_parens)]")
        self.write("#[derive(Debug)]")
        self.write("struct __PyException { kind: &'static str, message: String }")
        self.write()
        for line in [
            "#[derive(Debug, Clone)]",
            "struct __PyDict<K, V> { entries: Vec<(K, V)> }",
            "impl<K: PartialEq, V> __PyDict<K, V> {",
            "    fn new() -> Self { Self { entries: Vec::new() } }",
            "    fn len(&self) -> usize { self.entries.len() }",
            "    fn is_empty(&self) -> bool { self.entries.is_empty() }",
            "    fn clear(&mut self) { self.entries.clear(); }",
            "    fn insert(&mut self, key: K, value: V) -> Option<V> {",
            "        if let Some(index) = self.entries.iter().position(|(old, _)| old == &key) {",
            "            Some(std::mem::replace(&mut self.entries[index].1, value))",
            "        } else { self.entries.push((key, value)); None }",
            "    }",
            "    fn get(&self, key: &K) -> Option<&V> { self.entries.iter().find(|(old, _)| old == key).map(|(_, value)| value) }",
            "    fn remove(&mut self, key: &K) -> Option<V> {",
            "        let index = self.entries.iter().position(|(old, _)| old == key)?;",
            "        Some(self.entries.remove(index).1)",
            "    }",
            "    fn contains_key(&self, key: &K) -> bool { self.entries.iter().any(|(old, _)| old == key) }",
            "    fn keys(&self) -> impl Iterator<Item = &K> { self.entries.iter().map(|(key, _)| key) }",
            "    fn values(&self) -> impl Iterator<Item = &V> { self.entries.iter().map(|(_, value)| value) }",
            "    fn iter(&self) -> impl Iterator<Item = (&K, &V)> { self.entries.iter().map(|(key, value)| (key, value)) }",
            "}",
            "impl<K: PartialEq, V, const N: usize> From<[(K, V); N]> for __PyDict<K, V> {",
            "    fn from(entries: [(K, V); N]) -> Self {",
            "        let mut result = Self::new();",
            "        for (key, value) in entries { result.insert(key, value); }",
            "        result",
            "    }",
            "}",
            "",
        ]:
            self.write(line)
        found = False
        import_lines = []
        self.globals = {}
        self.function_signatures = {}
        self.uses_input = False
        self.uses_parse = False
        executable = []
        # First collect immutable scalar module constants. Names mutated later
        # remain local variables in main rather than becoming Rust consts.
        mutated_names = {n.target.id for n in ast.walk(module) if isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name)}
        self.mutable_module_names = mutated_names
        for top in module.body:
            if isinstance(top, ast.Assign) and len(top.targets) == 1 and isinstance(top.targets[0], ast.Name) and top.targets[0].id not in mutated_names and isinstance(top.value, ast.Constant) and isinstance(top.value.value, (int, float, bool, str)):
                self.globals[top.targets[0].id] = self.infer_constant_type(top.value)
        self._infer_functions(module)
        self._prepare_empty_lists(module)
        self._prepare_empty_dicts(module)
        for top in module.body:
            if isinstance(top, ast.FunctionDef):
                pass
            elif isinstance(top, ast.Assign) and len(top.targets) == 1 and isinstance(top.targets[0], ast.Name):
                value = top.value
                if isinstance(value, ast.Constant) and isinstance(value.value, (int, float, bool, str)) and top.targets[0].id not in self.mutable_module_names:
                    self.globals[top.targets[0].id] = self.infer_constant_type(value)
                else:
                    executable.append(top)
            elif isinstance(top, (ast.Import, ast.ImportFrom)):
                if isinstance(top, ast.Import):
                    for alias in top.names:
                        # These imports are compile-time/no-op in this Rust subset.
                        # Referencing their Python module objects remains unsupported.
                        if alias.name not in ("os", "cython"):
                            _unsupported(top, f"module import {alias.name!r} has no Rust runtime mapping")
                elif top.module == "collections":
                    for alias in top.names:
                        if alias.name not in ("HashMap", "HashSet"):
                            _unsupported(top, f"from collections import {alias.name!r} is not supported")
                        import_lines.append(f"use std::collections::{alias.name} as {_ident(alias.asname or alias.name)};")
                elif top.module == "typing":
                    allowed_annotations = {"Optional", "List", "Set", "Dict", "Tuple"}
                    for alias in top.names:
                        if alias.name not in allowed_annotations:
                            _unsupported(top, f"typing import {alias.name!r} is unsupported")
                else:
                    _unsupported(top, f"from-import module {top.module!r} has no Rust runtime mapping")
            elif isinstance(top, ast.Expr) and isinstance(top.value, ast.Constant) and isinstance(top.value.value, str):
                continue
            elif isinstance(top, (ast.FunctionDef,)):
                continue
            else:
                executable.append(top)
        for line in sorted(set(import_lines)):
            self.write(line)
        if import_lines:
            self.write()
        for name, typ in self.globals.items():
            value_node = next(top.value for top in module.body if isinstance(top, ast.Assign) and len(top.targets) == 1 and isinstance(top.targets[0], ast.Name) and top.targets[0].id == name)
            value = json.dumps(value_node.value, ensure_ascii=True) if typ == "&'static str" else self.expr(value_node)
            self.write(f"pub const {_ident(name)}: {typ} = {value};")
        if self.globals:
            self.write()
        for node in module.body:
            if isinstance(node, ast.FunctionDef):
                found = True
                self.emit_function(node)
        if executable:
            found = True
            self.write("pub fn main() {")
            self.indent += 1
            self.env = {}
            self.container_parameters = set()
            for stmt in executable:
                # Determine which bindings introduced by a try are referenced by
                # later top-level statements before emitting the try lowering.
                self._try_following_loads = set()
                for later in executable[executable.index(stmt) + 1:]:
                    self._try_following_loads.update(n.id for n in ast.walk(later) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load))
                self.emit_statement(stmt, "()")
            self._try_following_loads = set()
            self.indent -= 1
            self.write("}")
            self.write()
        if not found:
            _unsupported(module, "module must contain at least one function or executable statement")
        helper = []
        if self.uses_input:
            helper.extend([
                "fn __py_input(prompt: String) -> String {",
                "    use std::io::Write;",
                "    print!(\"{}\", prompt);",
                "    let _ = std::io::stdout().flush();",
                "    let mut line = String::new();",
                "    match std::io::stdin().read_line(&mut line) {",
                "        Ok(0) => std::panic::panic_any(__PyException { kind: \"EOFError\", message: String::from(\"EOF when reading a line\") }),",
                "        Ok(_) => {},",
                "        Err(error) => std::panic::panic_any(__PyException { kind: \"OSError\", message: error.to_string() }),",
                "    }",
                "    while line.ends_with('\\n') || line.ends_with('\\r') { line.pop(); }",
                "    line",
                "}",
                "",
            ])
        if self.uses_parse:
            helper.extend([
                "fn __py_int(value: String) -> i64 {",
                "    match value.trim().parse::<i64>() {",
                "        Ok(number) => number,",
                "        Err(_) => std::panic::panic_any(__PyException { kind: \"ValueError\", message: format!(\"invalid literal for int(): {:?}\", value) }),",
                "    }",
                "}",
                "fn __py_float(value: String) -> f64 {",
                "    match value.trim().parse::<f64>() {",
                "        Ok(number) => number,",
                "        Err(_) => std::panic::panic_any(__PyException { kind: \"ValueError\", message: format!(\"could not convert string to float: {:?}\", value) }),",
                "    }",
                "}",
                "",
            ])
        if helper:
            self.lines[7:7] = helper
        return "\n".join(self.lines).rstrip() + "\n"


def transpile(source, filename="<string>"):
    """Translate the supported, explicitly typed Python subset to Rust text."""
    return RustEmitter().emit(source, filename)
