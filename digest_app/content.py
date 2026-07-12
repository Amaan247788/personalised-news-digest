from __future__ import annotations

from .models import Article


MAX_ARTICLE_CHARS = 18_000


def resolve_publisher_url(url: str) -> str:
    if "news.google.com/" not in url:
        return url
    try:
        from googlenewsdecoder import gnewsdecoder

        result = gnewsdecoder(url)
        if result.get("status") and result.get("decoded_url"):
            return str(result["decoded_url"])
    except Exception:
        pass
    return url


def extract_article_text(article: Article) -> tuple[str, bool]:
    """Extract readable publisher text, falling back to RSS metadata."""

    try:
        import trafilatura

        publisher_url = resolve_publisher_url(article.url)
        article.url = publisher_url
        downloaded = trafilatura.fetch_url(publisher_url)
        if downloaded:
            extracted = trafilatura.extract(
                downloaded,
                include_comments=False,
                include_tables=False,
                favor_precision=True,
            )
            if extracted and len(extracted.split()) >= 80:
                return extracted[:MAX_ARTICLE_CHARS], True
    except Exception:
        pass

    fallback = "\n\n".join(part for part in (article.title, article.description) if part)
    return fallback[:MAX_ARTICLE_CHARS], False
