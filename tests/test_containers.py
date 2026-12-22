import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from rustpython import RustTranspileError, transpile


class ContainerAndDefaultArgumentTests(unittest.TestCase):
    def compile_and_run(self, source):
        rust = transpile(source)
        if not shutil.which("rustc"):
            self.skipTest("rustc is not installed")
        with tempfile.TemporaryDirectory() as tmp:
            rs = Path(tmp) / "program.rs"
            exe = Path(tmp) / "program"
            rs.write_text(rust, encoding="utf-8")
            subprocess.run(["rustc", "--edition=2021", str(rs), "-o", str(exe)], check=True, capture_output=True, text=True)
            return subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout

    def test_positional_defaults_keyword_arguments_and_optional_none(self):
        source = '''\
from typing import Optional
def surround(text: str, prefix: str = "<", suffix: str = ">") -> str:
    return prefix + text + suffix
def choose(value: int = 5) -> int:
    return value * 2
def fallback(value: Optional[int] = None) -> int:
    return value.unwrap_or(9)
print(surround("rust"))
print(surround(text="py", suffix="!", prefix="["))
print(choose(), choose(4), choose(value=7))
print(fallback(), fallback(3), fallback(value=None))
'''
        output = self.compile_and_run(source)
        self.assertEqual(output, "<rust>\n[py!\n10 8 14\n9 3 9\n")

    def test_mutable_literal_defaults_compile_with_fresh_per_call_value(self):
        source = '''\
def append_and_size(values: list[int] = [1]) -> int:
    values.append(2)
    return len(values)
print(append_and_size(), append_and_size())
'''
        self.assertEqual(self.compile_and_run(source), "2 2\n")

    def test_list_dictionary_operations_and_empty_annotated_literals(self):
        source = '''\
items: list[int] = []
items.append(3)
items.extend([1, 2])
items[-1] = 4
items.reverse()
print(items[-1], items[:2])
print(items.count(4), items.index(4), 2 in items)
items.sort()
print(items.pop(), items)
lookup: dict[str, int] = {}
lookup["a"] = 4
lookup["b"] = 6
extra = {"c": 5}
lookup.update(extra)
print(lookup["a"], lookup.get("missing"), lookup.get("none", 0))
print("a" in lookup, len(lookup))
print(sum(lookup.values()))
print(lookup.keys())
print(lookup.items())
print(lookup.pop("b"), lookup.pop("not-present", -1))
'''
        output = self.compile_and_run(source)
        lines = output.splitlines()
        self.assertEqual(lines[:6], ["3 [4, 1]", "1 0 False", "4 [1, 3]", "4 None 0", "True 3", "15"])
        self.assertEqual(lines[6], '["a", "b", "c"]')
        self.assertEqual(lines[7], '[("a", 4), ("b", 6), ("c", 5)]')
        self.assertEqual(lines[8], "6 -1")

    def test_inferred_empty_dictionary_and_list_concatenation_repetition(self):
        source = '''\
left = [1, 2]
right = [3]
joined = left + right
repeated = [7] * 3
lookup = {}
lookup["answer"] = 42
print(joined, repeated)
print(lookup["answer"])
'''
        output = self.compile_and_run(source)
        self.assertEqual(output, "[1, 2, 3] [7, 7, 7]\n42\n")

    def test_mutable_containers_passed_to_functions_are_updated_in_place(self):
        source = '''\
def change(items: list[int], data: dict[str, int]) -> None:
    items.append(8)
    items[0] = 4
    data["new"] = 12
    data.update({"old": 3})
items = [1, 2]
data = {"old": 1}
change(items, data)
print(items)
print(data.keys(), data.values())
'''
        self.assertEqual(self.compile_and_run(source), '[4, 2, 8]\n["old", "new"] [3, 12]\n')

    def test_list_remove_uses_value_and_raises_for_missing_value(self):
        source = '''\
values = [2, 5, 2]
values.remove(2)
print(values)
try:
    values.remove(9)
except ValueError:
    print("missing")
'''
        self.assertEqual(self.compile_and_run(source), "[5, 2]\nmissing\n")

    def test_aliased_mutable_arguments_are_rejected(self):
        with self.assertRaisesRegex(RustTranspileError, "same mutable container more than once"):
            transpile('def pair(a: list[int], b: list[int]) -> None:\n    pass\nvalues = [1]\npair(values, values)\n')

    def test_container_argument_type_mismatches_are_rejected(self):
        with self.assertRaisesRegex(RustTranspileError, "list.append.*expects"):
            transpile('values: list[int] = []\nvalues.append("wrong")\nprint(len(values))\n')
        with self.assertRaisesRegex(RustTranspileError, "dictionary key type mismatch"):
            transpile('values: dict[str, int] = {}\nprint(values[1])\n')

    def test_default_binding_errors_are_reported(self):
        with self.assertRaisesRegex(RustTranspileError, "missing required"):
            transpile('def f(a: int, b: int = 2) -> int:\n    return a+b\nprint(f())\n')
        with self.assertRaisesRegex(RustTranspileError, "unexpected keyword"):
            transpile('def f(a: int = 1) -> int:\n    return a\nprint(f(other=2))\n')
        with self.assertRaisesRegex(RustTranspileError, "multiple values"):
            transpile('def f(a: int = 1) -> int:\n    return a\nprint(f(2, a=3))\n')


if __name__ == "__main__":
    unittest.main()
