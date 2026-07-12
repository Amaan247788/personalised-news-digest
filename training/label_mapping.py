from __future__ import annotations


APP_LABEL_MAP: dict[str, str] = {
    "TECH": "TECH",
    "SCIENCE": "SCIENCE",
    "ENVIRONMENT": "SCIENCE",
    "BUSINESS": "BUSINESS",
    "MONEY": "BUSINESS",
    "ENTERTAINMENT": "ENTERTAINMENT",
    "COMEDY": "ENTERTAINMENT",
    "MEDIA": "ENTERTAINMENT",
    "ARTS": "ENTERTAINMENT",
    "ARTS & CULTURE": "ENTERTAINMENT",
    "CULTURE & ARTS": "ENTERTAINMENT",
    "POLITICS": "POLITICS",
    "SPORTS": "SPORTS",
}


APP_CATEGORIES = (
    "BUSINESS",
    "ENTERTAINMENT",
    "POLITICS",
    "SCIENCE",
    "SPORTS",
    "TECH",
)


def map_source_category(category: str) -> str | None:
    return APP_LABEL_MAP.get(category)
