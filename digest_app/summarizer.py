from __future__ import annotations

import os
import re

from .models import Article


SUMMARY_INSTRUCTIONS = """You create concise, neutral news digests.
Summarize only facts supported by the supplied article text. Do not infer missing
details. Write 2-3 short sentences, followed by one sentence beginning
'Why it matters:'. If the supplied text is sparse, say that the summary is based
on limited source text."""


class ArticleSummarizer:
    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        self.api_key = os.getenv("OPENAI_API_KEY", "") if api_key is None else api_key
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

    @property
    def ai_enabled(self) -> bool:
        return bool(self.api_key)

    def summarize(self, article: Article, text: str) -> tuple[str, str]:
        if not self.ai_enabled:
            return _extractive_preview(text), "local preview"

        try:
            from openai import OpenAI

            client = OpenAI(api_key=self.api_key)
            response = client.responses.create(
                model=self.model,
                instructions=SUMMARY_INSTRUCTIONS,
                input=f"Headline: {article.title}\nSource: {article.source}\n\nArticle text:\n{text}",
            )
            summary = response.output_text.strip()
            if summary:
                return summary, f"OpenAI ({self.model})"
        except Exception as exc:
            preview = _extractive_preview(text)
            return f"{preview}\n\n_AI summary unavailable: {type(exc).__name__}._", "local fallback"

        return _extractive_preview(text), "local fallback"


def _extractive_preview(text: str) -> str:
    clean = " ".join(text.split())
    if not clean:
        return "No readable article text was available. Open the source to read the story."
    sentences = re.split(r"(?<=[.!?])\s+", clean)
    preview = " ".join(sentences[:3]).strip()
    if len(preview) > 700:
        preview = preview[:697].rsplit(" ", 1)[0] + "..."
    return preview
