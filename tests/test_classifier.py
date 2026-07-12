import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from digest_app import classifier as classifier_module
from digest_app.classifier import HeadlineClassifier, keyword_categories


class StubTitleModel:
    def predict(self, titles: list[str]) -> list[str]:
        return ["SPORTS"]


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

    def test_prefers_trained_title_model_when_available(self) -> None:
        with TemporaryDirectory() as directory:
            model_path = Path(directory) / "models" / "news_classifier.joblib"
            model_path.parent.mkdir(parents=True)
            model_path.touch()
            classifier_module._load_joblib_model.cache_clear()

            with patch.object(
                classifier_module,
                "_load_joblib_model",
                return_value=StubTitleModel(),
            ):
                classifier = HeadlineClassifier(project_root=Path(directory))
                self.assertEqual(
                    classifier.classify(
                        "AI startup raises investment for climate research",
                        "TECH",
                    ),
                    (["SPORTS"], "trained title model"),
                )


if __name__ == "__main__":
    unittest.main()
