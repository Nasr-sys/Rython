import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from rustpython import transpile

ROOT = Path(__file__).resolve().parents[1]


class ExtendedCompilerTests(unittest.TestCase):
    def rustc_available(self):
        return shutil.which("rustc") is not None

    def test_reported_cython_input_try_example_translates_and_runs(self):
        source = '''\
import os
import cython
dev = input("hello: ")
dk = "geg"
print("yshs")
try:
    de = "je"
except: pass
'''
        rust = transpile(source, "Tett.py")
        self.assertIn("__py_input", rust)
        self.assertIn('String::from("yshs")', rust)
        self.assertIn("catch_unwind", rust)
        self.assertNotIn('module import \'cython\'', rust)
        if not self.rustc_available():
            self.skipTest("rustc is not installed")
        with tempfile.TemporaryDirectory() as tmp:
            rs = Path(tmp) / "Tett.rs"
            exe = Path(tmp) / "Tett"
            rs.write_text(rust, encoding="utf-8")
            subprocess.run(["rustc", "--edition=2021", str(rs), "-o", str(exe)], check=True, capture_output=True, text=True)
            run = subprocess.run([str(exe)], input="hello\n", capture_output=True, text=True, check=True)
            self.assertEqual(run.stdout, "hello: yshs\n")

    def test_fstrings_string_methods_and_numeric_builtins_compile_and_run(self):
        source = '''\
def normalize(value: int) -> str:
    text = f" Number: {value} "
    text = text.strip().upper()
    return text.replace("NUMBER", "N")
def calculate(value: int) -> int:
    return sum([abs(value), 2]) + max(1, 3) + min(4, 5) + pow(2, 3)
print(normalize(7))
print(calculate(-6))
print(True, False, sep=",")
'''
        rust = transpile(source)
        if not self.rustc_available():
            self.skipTest("rustc is not installed")
        with tempfile.TemporaryDirectory() as tmp:
            rs = Path(tmp) / "features.rs"
            exe = Path(tmp) / "features"
            rs.write_text(rust, encoding="utf-8")
            subprocess.run(["rustc", "--edition=2021", str(rs), "-o", str(exe)], check=True, capture_output=True, text=True)
            run = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
            self.assertEqual(run.stdout, "N: 7\n23\nTrue,False\n")

    def test_over_1000_line_fixture_translates_and_compiles(self):
        fixture = ROOT / "tests" / "fixtures" / "stress_1000.py"
        source = fixture.read_text(encoding="utf-8")
        self.assertGreater(len(source.splitlines()), 1000)
        rust = transpile(source, str(fixture))
        self.assertIn("pub fn stress_000", rust)
        self.assertIn("pub fn stress_219", rust)
        if not self.rustc_available():
            self.skipTest("rustc is not installed")
        with tempfile.TemporaryDirectory() as tmp:
            rs = Path(tmp) / "stress.rs"
            exe = Path(tmp) / "stress"
            rs.write_text(rust, encoding="utf-8")
            subprocess.run(["rustc", "--edition=2021", str(rs), "-o", str(exe)], check=True, capture_output=True, text=True)
            run = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
            self.assertEqual(run.stdout, "stress fixture compiled\n")


if __name__ == "__main__":
    unittest.main()
