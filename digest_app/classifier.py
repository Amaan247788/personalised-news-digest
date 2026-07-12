from __future__ import annotations

import pickle
import re
import warnings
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
def _load_pickles(model_path: str, vectorizer_path: str):
    # scikit-learn warns when an artifact was trained on another minor version.
    # The prediction path is guarded and falls back safely if it is incompatible.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with open(model_path, "rb") as model_file:
            model = pickle.load(model_file)
        with open(vectorizer_path, "rb") as vectorizer_file:
            vectorizer = pickle.load(vectorizer_file)
    return model, vectorizer


@lru_cache(maxsize=4)
def _load_joblib_model(model_path: str):
    import joblib

    return joblib.load(model_path)


def keyword_categories(text: str) -> list[str]:
    """Return broad categories using whole-word/phrase matching.

    Whole-word matching avoids the legacy classifier's false positives such as
    matching the keyword ``it`` inside unrelated words.
    """

    normalized = " ".join(re.findall(r"[a-z0-9]+", text.lower()))
    return [
        category
        for category, keywords in CATEGORY_KEYWORDS.items()
        if any(re.search(rf"\b{re.escape(keyword)}\b", normalized) for keyword in keywords)
    ]


class HeadlineClassifier:
    """Hybrid rules + optional legacy Random Forest classifier.

    The original model artifacts are intentionally optional because they are
    gitignored. A feed topic is the final fallback so a clean deployment still
    produces a digest.
    """

    def __init__(self, project_root: Path | None = None) -> None:
        self.project_root = project_root or Path.cwd()
        self._title_model = None
        self._title_model_checked = False
        self._model = None
        self._vectorizer = None
        self._model_checked = False

    def classify(self, title: str, feed_category: str = "") -> tuple[list[str], str]:
        title_prediction = self._predict_with_title_model(title)
        if title_prediction:
            return title_prediction, "trained title model"

        matches = keyword_categories(title)
        if matches:
            return matches, "keyword rules"

        prediction = self._predict_with_legacy_model(title)
        if prediction:
            return prediction, "trained model"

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

    def _load_legacy_model(self) -> bool:
        if self._model_checked:
            return self._model is not None and self._vectorizer is not None

        self._model_checked = True
        artifact_pairs = (
            (
                self.project_root / "random_forest_model.pickle",
                self.project_root / "tfidf_vectorizer.pickle",
            ),
            (
                self.project_root / "models" / "legacy" / "random_forest_model.pickle",
                self.project_root / "models" / "legacy" / "tfidf_vectorizer.pickle",
            ),
        )

        for model_path, vectorizer_path in artifact_pairs:
            if not model_path.exists() or not vectorizer_path.exists():
                continue
            try:
                self._model, self._vectorizer = _load_pickles(
                    str(model_path.resolve()), str(vectorizer_path.resolve())
                )
            except Exception:
                self._model = None
                self._vectorizer = None
                continue
            return True
        return False

    def _predict_with_legacy_model(self, title: str) -> list[str]:
        if not self._load_legacy_model():
            return []

        try:
            from scipy import sparse

            cleaned = " ".join(re.findall(r"[a-z]+", title.lower()))
            text_features = self._vectorizer.transform([cleaned])
            words = len(title.split())
            # The training pipeline appended ten numeric features. The live RSS
            # feed has no article description, so use the same headline-derived
            # length fields and neutral values for sentiment/entity fields.
            numeric = [[len(title), len(title), words, words, 0, 0, 0, 0, 0, 0]]
            features = sparse.hstack([text_features, sparse.csr_matrix(numeric)])
            probabilities = self._model.predict_proba(features)[0]
            best_index = int(probabilities.argmax())
            if float(probabilities[best_index]) < 0.5:
                return []
            prediction = str(self._model.classes_[best_index]).upper()
        except Exception:
            return []

        return [prediction] if prediction in AVAILABLE_CATEGORIES else []


def category_overlap(categories: Iterable[str], selected: Iterable[str]) -> int:
    return len(set(categories) & set(selected))
