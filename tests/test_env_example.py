import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class TestEnvExample(unittest.TestCase):
    def test_env_example_non_empty(self):
        content = (ROOT / '.env.example').read_text()
        self.assertGreater(len(content.strip()), 0)
