from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from digest_app.classifier import AVAILABLE_CATEGORIES
from digest_app.pipeline import build_digest


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_OPENAI_MODEL = "gpt-4.1-mini"

st.set_page_config(
    page_title="The Daily Mix",
    page_icon="🗞️",
    layout="wide",
)

st.markdown(
    """
    <style>
      .block-container {max-width: 1120px; padding-top: 2.4rem;}
      [data-testid="stSidebar"] {border-right: 1px solid rgba(128,128,128,.2);}
      .eyebrow {letter-spacing: .12em; text-transform: uppercase; font-size: .76rem; opacity: .65;}
      .hero-title {font-size: clamp(2.6rem, 7vw, 5.2rem); line-height: .95; margin: .25rem 0 1rem;}
      .hero-copy {font-size: 1.15rem; max-width: 700px; opacity: .78; margin-bottom: 2rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


def configured_secret(name: str, default: str = "") -> str:
    secrets_paths = (
        Path.home() / ".streamlit" / "secrets.toml",
        PROJECT_ROOT / ".streamlit" / "secrets.toml",
    )
    if not any(path.exists() for path in secrets_paths):
        return default
    return st.secrets.get(name, default)


def configured_api_key() -> str:
    return os.getenv("OPENAI_API_KEY", "") or configured_secret("OPENAI_API_KEY", "")


def configured_model() -> str:
    return os.getenv("OPENAI_MODEL", "") or configured_secret("OPENAI_MODEL", DEFAULT_OPENAI_MODEL)


st.markdown('<div class="eyebrow">Personalised intelligence · live</div>', unsafe_allow_html=True)
st.markdown('<h1 class="hero-title">The Daily Mix</h1>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-copy">Fresh headlines, classified by your machine-learning pipeline '
    'and distilled into a digest built around what you care about.</div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Build your digest")
    categories = st.multiselect(
        "Topics",
        options=list(AVAILABLE_CATEGORIES),
        default=["TECH", "BUSINESS"],
        format_func=str.title,
    )
    per_category = st.slider("Stories per topic", min_value=1, max_value=3, value=2)

    api_key = configured_api_key()
    if not api_key:
        with st.expander("Enable AI summaries"):
            api_key = st.text_input(
                "OpenAI API key",
                type="password",
                help="Used only for this browser session and never written to the repository.",
            )
            st.caption("Without a key, the app still runs with local extractive previews.")
    else:
        st.success("AI summaries enabled", icon="✓")

    generate = st.button(
        "Generate my digest",
        type="primary",
        use_container_width=True,
        disabled=not categories,
    )

    st.divider()
    st.caption("Google News RSS · hybrid classification · publisher extraction · OpenAI summaries")

if generate:
    progress_bar = st.progress(0)
    status = st.empty()

    def show_progress(message: str, fraction: float) -> None:
        status.write(message)
        progress_bar.progress(min(max(fraction, 0.0), 1.0))

    try:
        st.session_state["digest"] = build_digest(
            categories=categories,
            per_category=per_category,
            api_key=api_key,
            model=configured_model(),
            project_root=PROJECT_ROOT,
            progress=show_progress,
        )
        st.session_state["digest_categories"] = categories
        progress_bar.empty()
        status.empty()
    except Exception as exc:
        progress_bar.empty()
        status.empty()
        st.error(f"The digest could not be generated: {exc}")

digest = st.session_state.get("digest")
if digest:
    total = sum(len(items) for items in digest.values())
    st.subheader(f"Your briefing · {total} stories")
    st.caption("Generated from live feeds. Always open the original source for full context.")

    for category, items in digest.items():
        st.markdown(f"## {category.title()}")
        if not items:
            st.info("No matching stories were available in this feed window.")
            continue

        for item in items:
            article = item.article
            with st.container(border=True):
                st.markdown(f"### [{article.title}]({article.url})")
                metadata = [value for value in (article.source, article.published.strftime("%d %b · %H:%M") if article.published else "") if value]
                if metadata:
                    st.caption(" · ".join(metadata))
                st.write(item.summary)
                extraction = "full article" if item.extraction_succeeded else "limited RSS text"
                st.caption(
                    f"Summary: {item.summary_method} · Source text: {extraction} · "
                    f"Classified by: {article.classification_method}"
                )
elif not generate:
    st.info("Choose your topics, then generate a live digest. The first run can take a minute while articles are opened.")
