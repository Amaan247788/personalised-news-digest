import unittest

from digest_app.models import Article
from digest_app.summarizer import ArticleSummarizer


class SummarizerTests(unittest.TestCase):
    def test_without_key_uses_local_preview(self) -> None:
        summarizer = ArticleSummarizer(api_key="")
        summary, method = summarizer.summarize(
            Article(title="Test", url="https://example.com"),
            "First sentence. Second sentence. Third sentence. Fourth sentence.",
        )
        self.assertEqual(summary, "First sentence. Second sentence. Third sentence.")
        self.assertEqual(method, "local preview")


if __name__ == "__main__":
    unittest.main()
