from __future__ import annotations

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from html import unescape
from urllib.parse import quote_plus

from .models import Article


GOOGLE_NEWS_SEARCH = "https://news.google.com/rss/search"


def google_news_url(category: str, language: str = "en-US", country: str = "US") -> str:
    language_code = language.split("-")[0]
    query = quote_plus(f"{category.lower()} when:1d")
    return (
        f"{GOOGLE_NEWS_SEARCH}?q={query}&hl={language}"
        f"&gl={country}&ceid={country}:{language_code}"
    )


def fetch_category_feed(category: str, limit: int = 20) -> list[Article]:
    try:
        import feedparser
    except ImportError as exc:
        raise RuntimeError("feedparser is not installed. Run pip install -r requirements-demo.txt") from exc

    feed = feedparser.parse(
        google_news_url(category),
        request_headers={"User-Agent": "PersonalisedNewsDigest/1.0"},
    )
    if getattr(feed, "bozo", False) and not getattr(feed, "entries", []):
        raise RuntimeError(f"Google News RSS could not be read for {category}.")

    articles: list[Article] = []
    for entry in feed.entries[:limit]:
        published = _parse_published(entry.get("published", ""))
        source = entry.get("source", {})
        source_name = source.get("title", "") if isinstance(source, dict) else ""
        articles.append(
            Article(
                title=unescape(entry.get("title", "")).strip(),
                url=entry.get("link", "").strip(),
                published=published,
                source=source_name,
                description=_plain_text(entry.get("summary", "")),
                feed_category=category,
            )
        )
    return [article for article in articles if article.title and article.url]


def fetch_news(categories: list[str], per_feed: int = 20) -> list[Article]:
    articles: list[Article] = []
    seen: set[str] = set()
    for category in categories:
        for article in fetch_category_feed(category, limit=per_feed):
            key = article.url or article.title.casefold()
            if key not in seen:
                seen.add(key)
                articles.append(article)
    return articles


def _parse_published(value: str) -> datetime | None:
    if not value:
        return None
    try:
        parsed = parsedate_to_datetime(value)
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    except (TypeError, ValueError, OverflowError):
        return None


def _plain_text(value: str) -> str:
    import re

    return " ".join(unescape(re.sub(r"<[^>]+>", " ", value)).split())
