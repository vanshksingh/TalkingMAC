import py_compile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class TestSyntax(unittest.TestCase):
    def test_all_python_files_compile(self):
        py_files = [ROOT / "config.py", ROOT / "main.py"]
        for folder in ("ai", "ui", "voice", "tests"):
            py_files.extend(sorted((ROOT / folder).glob("*.py")))

        for path in py_files:
            with self.subTest(file=path.name):
                py_compile.compile(str(path), doraise=True)
