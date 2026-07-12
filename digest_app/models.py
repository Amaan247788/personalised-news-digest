from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


@dataclass(slots=True)
class Article:
    title: str
    url: str
    published: datetime | None = None
    source: str = ""
    description: str = ""
    feed_category: str = ""
    categories: list[str] = field(default_factory=list)
    classification_method: str = ""


@dataclass(slots=True)
class DigestItem:
    article: Article
    summary: str
    extraction_succeeded: bool
    summary_method: str
