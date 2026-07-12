from __future__ import annotations

from pathlib import Path
from typing import Callable

from .classifier import HeadlineClassifier
from .content import extract_article_text
from .models import Article, DigestItem
from .selection import select_articles
from .sources import fetch_news
from .summarizer import ArticleSummarizer


ProgressCallback = Callable[[str, float], None]


def build_digest(
    categories: list[str],
    per_category: int = 2,
    api_key: str | None = None,
    model: str | None = None,
    project_root: Path | None = None,
    progress: ProgressCallback | None = None,
) -> dict[str, list[DigestItem]]:
    notify = progress or (lambda _message, _fraction: None)
    notify("Fetching fresh Google News RSS feeds", 0.05)
    articles = fetch_news(categories)

    classifier = HeadlineClassifier(project_root=project_root)
    for article in articles:
        article.categories, article.classification_method = classifier.classify(
            article.title, article.feed_category
        )

    notify(f"Classified {len(articles)} headlines", 0.25)
    chosen = select_articles(articles, categories, per_category)
    total = sum(len(items) for items in chosen.values())
    if total == 0:
        return {category: [] for category in categories}

    summarizer = ArticleSummarizer(api_key=api_key, model=model)
    digest: dict[str, list[DigestItem]] = {category: [] for category in categories}
    completed = 0
    for category in categories:
        for article in chosen.get(category, []):
            notify(f"Reading: {article.title}", 0.25 + 0.7 * completed / total)
            text, extracted = extract_article_text(article)
            summary, method = summarizer.summarize(article, text)
            digest[category].append(
                DigestItem(
                    article=article,
                    summary=summary,
                    extraction_succeeded=extracted,
                    summary_method=method,
                )
            )
            completed += 1

    notify("Your personalised digest is ready", 1.0)
    return digest
