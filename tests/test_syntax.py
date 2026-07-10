import py_compile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class TestSyntax(unittest.TestCase):
    def test_top_level_compiles(self):
        for name in ['config.py', 'main.py']:
            py_compile.compile(str(ROOT / name), doraise=True)
