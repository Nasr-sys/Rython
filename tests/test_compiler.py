import tempfile
import unittest
from pathlib import Path
from rustpython import RustTranspileError, transpile
from rustpython.compiler import compile_file

class CompilerTests(unittest.TestCase):
    def test_typed_function(self):
        rust = transpile('def square(x: int) -> int:\n    return x * x\n')
        self.assertIn('pub fn square', rust)
        self.assertIn('i64', rust)

    def test_top_level_print_and_loop(self):
        rust = transpile('for i in range(3):\n    print(i)\n')
        self.assertIn('pub fn main()', rust)

    def test_string_and_if(self):
        rust = transpile('def label(x: int) -> str:\n    if x < 0:\n        return "negative"\n    else:\n        return "positive"\n')
        self.assertIn('pub fn label', rust)

    def test_rejects_untyped_function_clearly(self):
        with self.assertRaisesRegex(RustTranspileError, 'type annotation'):
            transpile('def square(x):\n    return x*x\n')

    def test_invalid_syntax(self):
        with self.assertRaises(RustTranspileError):
            transpile('def broken(:\n pass')

    def test_file_api(self):
        with tempfile.TemporaryDirectory() as d:
            src, out = Path(d)/'a.py', Path(d)/'a.rs'
            src.write_text('print("hello")\n', encoding='utf-8')
            compile_file(src, out)
            self.assertTrue(out.exists())
            self.assertIn('pub fn main()', out.read_text())

if __name__ == '__main__':
    unittest.main()

class InferenceRegressionTests(unittest.TestCase):
    def test_unannotated_functions_and_list_workflow(self):
        source = '''\
def square(x):
    return x * x
for i in range(5):
    print(square(i))
def classify(value):
    if value < 0:
        return "negative"
    else:
        if value == 0:
            return "zero"
        else:
            return "positive"
numbers = [-4, 0, 3, 7]
positive_numbers = []
total = 0
for number in numbers:
    total += number
    if number > 0:
        positive_numbers.append(number)
    print("value", number, classify(number), sep=" | ")
print("total", total, sep=" = ")
print("positive count", len(positive_numbers), sep=" = ")
print("first positive", positive_numbers[0], sep=" = ")
print("squares:")
for index in range(len(numbers)):
    print(numbers[index] * numbers[index])
'''
        rust = transpile(source)
        self.assertIn('pub fn square(x: i64) -> i64', rust)
        self.assertIn('pub fn classify(value: i64) -> String', rust)
        self.assertIn('let mut positive_numbers: Vec<i64> = Vec::<i64>::new();', rust)
        self.assertIn('positive_numbers.push(number);', rust)
        self.assertIn('total += number;', rust)
        self.assertIn('__py_seq.get(__py_index as usize)', rust)
