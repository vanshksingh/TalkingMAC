import unittest

try:
    from ai.llm_manager import LLMManager
    from ai.tools import friendly_source_name
    DEPS_AVAILABLE = True
except ImportError:
    DEPS_AVAILABLE = False


@unittest.skipUnless(DEPS_AVAILABLE, "Optional runtime dependencies not installed")
class TestAIHelpers(unittest.TestCase):
    def test_friendly_source_name(self):
        self.assertEqual(friendly_source_name(""), "Unknown source")
        self.assertEqual(friendly_source_name("https://www.the-verge.com/2025/01/story"), "The Verge")
        self.assertEqual(friendly_source_name("https://example.com/path?a=1"), "Example")

    def test_cleanup_tool_response_strips_urls_and_separators(self):
        raw = "Check [this article](https://www.the-verge.com/news) for details.\n---\nSee https://example.com/page\nNo links here."
        cleaned = LLMManager._cleanup_tool_response(raw)
        self.assertNotIn("https://", cleaned)
        self.assertNotIn("---", cleaned)
        self.assertNotIn("links", cleaned.lower())
        self.assertIn("this article", cleaned)
        self.assertIn("Example", cleaned)

    def test_coerce_content(self):
        self.assertEqual(LLMManager._coerce_content("hello"), "hello")
        self.assertEqual(
            LLMManager._coerce_content(["a", {"text": "b"}, 123]),
            "a\nb\n123",
        )
