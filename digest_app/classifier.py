from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Iterable


CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "TECH": (
        "ai",
        "artificial intelligence",
        "automation",
        "chip",
        "cloud",
        "computer",
        "cybersecurity",
        "data",
        "digital",
        "internet",
        "machine learning",
        "robot",
        "semiconductor",
        "software",
        "startup",
        "tech",
        "technology",
    ),
    "BUSINESS": (
        "acquisition",
        "business",
        "company",
        "economy",
        "earnings",
        "finance",
        "investment",
        "market",
        "merger",
        "stock",
    ),
    "ENTERTAINMENT": (
        "actor",
        "album",
        "celebrity",
        "entertainment",
        "film",
        "movie",
        "music",
        "series",
        "singer",
        "television",
    ),
    "POLITICS": (
        "campaign",
        "congress",
        "election",
        "government",
        "minister",
        "parliament",
        "policy",
        "politics",
        "president",
        "senate",
    ),
    "SCIENCE": (
        "astronomy",
        "biology",
        "climate",
        "discovery",
        "experiment",
        "nasa",
        "research",
        "science",
        "scientist",
        "space",
        "study",
    ),
    "SPORTS": (
        "athlete",
        "basketball",
        "championship",
        "cricket",
        "football",
        "game",
        "league",
        "match",
        "olympics",
        "soccer",
        "sports",
        "tennis",
        "tournament",
    ),
}

AVAILABLE_CATEGORIES = tuple(CATEGORY_KEYWORDS)


@lru_cache(maxsize=4)
def _load_joblib_model(model_path: str):
    import joblib

    return joblib.load(model_path)


def keyword_categories(text: str) -> list[str]:
    """Return broad categories using whole-word/phrase matching.

    Whole-word matching avoids false positives such as matching short keywords
    inside unrelated words.
    """

    normalized = " ".join(re.findall(r"[a-z0-9]+", text.lower()))
    return [
        category
        for category, keywords in CATEGORY_KEYWORDS.items()
        if any(re.search(rf"\b{re.escape(keyword)}\b", normalized) for keyword in keywords)
    ]


class HeadlineClassifier:
    """Headline classifier with safe fallbacks.

    The trained title model is optional because the binary artifact is ignored
    by git. Keyword rules and the RSS feed topic keep the app usable in a clean
    checkout before the model is trained.
    """

    def __init__(self, project_root: Path | None = None) -> None:
        self.project_root = project_root or Path.cwd()
        self._title_model = None
        self._title_model_checked = False

    def classify(self, title: str, feed_category: str = "") -> tuple[list[str], str]:
        title_prediction = self._predict_with_title_model(title)
        if title_prediction:
            return title_prediction, "trained title model"

        matches = keyword_categories(title)
        if matches:
            return matches, "keyword rules"

        if feed_category in AVAILABLE_CATEGORIES:
            return [feed_category], "feed topic"

        return ["OTHER"], "fallback"

    def _load_title_model(self) -> bool:
        if self._title_model_checked:
            return self._title_model is not None

        self._title_model_checked = True
        model_path = self.project_root / "models" / "news_classifier.joblib"
        if not model_path.exists():
            return False

        try:
            self._title_model = _load_joblib_model(str(model_path.resolve()))
        except Exception:
            self._title_model = None
            return False
        return True

    def _predict_with_title_model(self, title: str) -> list[str]:
        if not self._load_title_model():
            return []

        try:
            prediction = str(self._title_model.predict([title])[0]).upper()
        except Exception:
            return []

        return [prediction] if prediction in AVAILABLE_CATEGORIES else []


def category_overlap(categories: Iterable[str], selected: Iterable[str]) -> int:
    return len(set(categories) & set(selected))
