import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class TestEnvExample(unittest.TestCase):
    def test_env_example_non_empty(self):
        content = (ROOT / ".env.example").read_text()
        self.assertGreater(len(content.strip()), 0)

    def test_env_example_contains_core_keys(self):
        content = (ROOT / ".env.example").read_text()
        for key in (
            "AI_BACKEND=",
            "LLM_INTERACTION_MODE=",
            "OLLAMA_MODEL=",
            "STT_ENGINE=",
            "UI_WINDOW_MODE=",
        ):
            with self.subTest(key=key):
                self.assertIn(key, content)
