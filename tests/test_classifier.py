import unittest

from digest_app.classifier import HeadlineClassifier, keyword_categories


class KeywordClassifierTests(unittest.TestCase):
    def test_matches_multiple_categories(self) -> None:
        self.assertEqual(
            keyword_categories("AI startup raises investment for climate research"),
            ["TECH", "BUSINESS", "SCIENCE"],
        )

    def test_does_not_match_substrings(self) -> None:
        self.assertEqual(keyword_categories("Britain announces a new transit plan"), [])

    def test_uses_feed_topic_when_no_rule_or_model_is_available(self) -> None:
        classifier = HeadlineClassifier(project_root=None)
        classifier.project_root = classifier.project_root / "missing-model-directory"
        self.assertEqual(
            classifier.classify("A quiet day in the headlines", "SPORTS"),
            (["SPORTS"], "feed topic"),
        )


if __name__ == "__main__":
    unittest.main()
