import unittest
from datetime import datetime, timezone

from digest_app.models import Article
from digest_app.selection import select_articles


class SelectionTests(unittest.TestCase):
    def test_prefers_multi_category_article_and_deduplicates_urls(self) -> None:
        shared = Article(
            title="AI company funds climate research",
            url="https://example.com/shared",
            published=datetime(2026, 6, 29, tzinfo=timezone.utc),
            categories=["TECH", "BUSINESS"],
        )
        tech = Article(
            title="New chip released",
            url="https://example.com/tech",
            published=datetime(2026, 6, 28, tzinfo=timezone.utc),
            categories=["TECH"],
        )
        business = Article(
            title="Markets close higher",
            url="https://example.com/business",
            published=datetime(2026, 6, 28, tzinfo=timezone.utc),
            categories=["BUSINESS"],
        )

        result = select_articles([tech, business, shared], ["TECH", "BUSINESS"], 1)

        urls = [article.url for articles in result.values() for article in articles]
        self.assertEqual(len(urls), len(set(urls)))
        self.assertIn("https://example.com/shared", urls)


if __name__ == "__main__":
    unittest.main()
