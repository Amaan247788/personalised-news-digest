from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone

from .classifier import category_overlap
from .models import Article


def select_articles(
    articles: list[Article], selected_categories: list[str], per_category: int
) -> dict[str, list[Article]]:
    """Choose recent, relevant articles without repeating a link in the digest."""

    selected: dict[str, list[Article]] = defaultdict(list)
    used_urls: set[str] = set()
    oldest = datetime.min.replace(tzinfo=timezone.utc)
    ranked = sorted(
        articles,
        key=lambda article: (
            category_overlap(article.categories, selected_categories),
            article.published or oldest,
        ),
        reverse=True,
    )

    for category in selected_categories:
        for article in ranked:
            if len(selected[category]) >= per_category:
                break
            if category not in article.categories or article.url in used_urls:
                continue
            selected[category].append(article)
            used_urls.add(article.url)

    return dict(selected)
