import unittest

from digest_app.content import resolve_publisher_url


class ContentTests(unittest.TestCase):
    def test_non_google_url_is_unchanged_without_network(self) -> None:
        url = "https://example.com/news/story"
        self.assertEqual(resolve_publisher_url(url), url)


if __name__ == "__main__":
    unittest.main()
