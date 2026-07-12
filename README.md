# Personalised News Digest

A portfolio-ready news application that collects fresh Google News RSS headlines,
classifies them by topic, selects stories around a reader's interests, extracts
publisher text, and produces a concise personalised digest.

The repository also contains the earlier model experiments that led to the demo,
but they are now isolated under `legacy/`. The clean application path is
`app.py` + the `digest_app/` package.

## Current project status

| Stage | Status | Notes |
|---|---|---|
| RSS collection | Working | Fetches category-specific Google News RSS searches from the last day. |
| Classification | Working with fallback | Headline-only ML classifier when trained, then keyword rules, then legacy artifacts/feed topic. |
| Personalisation | Working | Selects a configurable number of recent, non-duplicate stories per chosen topic. |
| Article extraction | Working with fallback | Uses `trafilatura`; blocked/paywalled pages fall back to limited RSS text. |
| AI summarisation | Working when configured | Uses the OpenAI Responses API; without a key, the app shows a local extractive preview. |
| Frontend | Working | Streamlit interface intended for a portfolio demo. |
| Automated tests | Working | Unit coverage for classification, selection, and no-key summarisation. |

## Architecture

```text
User topics
    ↓
Google News RSS feeds
    ↓
Hybrid headline classifier
  trained title model → keyword rules → legacy model → feed-topic fallback
    ↓
Recent, de-duplicated top stories per topic
    ↓
Publisher article extraction → RSS fallback
    ↓
OpenAI summary → local preview fallback
    ↓
Streamlit personalised digest
```

## Run the demo

Use a fresh environment instead of the old `venv/`; the checked-in environment
was created with an older Python/package combination and is not portable. The
old environment folders have been removed from the active project layout.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-demo.txt
streamlit run app.py
```

The app runs without an API key. To enable AI summaries, either enter a key in
the local sidebar or configure it before starting Streamlit:

```bash
export OPENAI_API_KEY="your-key"
export OPENAI_MODEL="gpt-5.4-mini"  # optional override
streamlit run app.py
```

Never commit a real API key. For Streamlit deployment, copy
`.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` locally or add the
same secret in the deployment dashboard.

## Run the tests

```bash
python -m unittest discover -s tests -v
```

The unit tests avoid network and paid API calls. A live smoke test requires
internet access and, for AI summaries, an OpenAI API key.

## Main files

```text
app.py                         Streamlit frontend
digest_app/sources.py          Google News RSS ingestion
digest_app/classifier.py       Rules + optional legacy model inference
digest_app/selection.py        Personalised story selection and de-duplication
digest_app/content.py          Publisher text extraction
digest_app/summarizer.py       OpenAI and local summary paths
digest_app/pipeline.py         End-to-end orchestration
tests/                         Offline unit tests
requirements-demo.txt          Demo-only dependencies
data/raw/                      Local Kaggle dataset location (ignored by git)
data/generated/                Reproducible RSS/CSV outputs (ignored by git)
training/                      Reproducible headline classifier training code
models/news_classifier_metrics.json
                              Saved metrics for the current classifier
models/legacy/                 Local legacy model artifacts (ignored by git)
legacy/experiments/            Older training and prototype scripts
legacy/requirements/           Requirements from older experiments
legacy/notes/                  Historical notes and model summaries
```

## Train the headline classifier

The current ML classifier is trained on headlines only because Google News RSS
classification happens before article extraction. This avoids reporting a score
from richer Kaggle fields that the live app does not have at prediction time.

Place the Kaggle `News_Category_Dataset_v3.json` file at:

```text
data/raw/News_Category_Dataset_v3.json
```

Then run:

```bash
python -m training.train_classifier
```

The script maps the Kaggle labels into six broad digest categories and uses a
stratified 80/20 row split:

- BUSINESS
- ENTERTAINMENT
- POLITICS
- SCIENCE
- SPORTS
- TECH

Current saved result:

| Metric | Score |
|---|---:|
| Accuracy | 83.78% |
| Macro F1 | 75.21% |
| Weighted F1 | 83.80% |
| Training rows | 67,044 |
| Test rows | 16,762 |

The model binary is saved locally as `models/news_classifier.joblib` and ignored
by git. The reproducible metrics are saved in
`models/news_classifier_metrics.json`.

## Legacy research files

The old research files are preserved under `legacy/` so they do not clutter the
demo path:

- `legacy/experiments/bert_model.py` actually trains a TF-IDF + Random Forest
  hierarchy despite its historical filename.
- `legacy/experiments/improved_model.py` and
  `legacy/experiments/trainingModel.py` contain earlier neural-network
  experiments.
- `legacy/experiments/webscrapper.py` is the original RSS-to-CSV classification
  script.
- `legacy/experiments/personalised_digest.py` is the original command-line
  selection and article extraction prototype.

The documented 99.97% legacy accuracy should not be used as a portfolio claim.
In `legacy/experiments/bert_model.py`, evaluation initializes `y_pred` from the
true test labels, which leaks the answers into the predictions. The current
portfolio-safe model claim is the headline-only six-category result reported in
`models/news_classifier_metrics.json`.

## Sensible next milestones

1. Record the Streamlit demo using two topics and one or two stories per topic.
2. Repair the legacy evaluation and publish an honest confusion matrix/F1 score.
3. Add cached summaries (SQLite is enough) to avoid paying twice for the same URL.
4. Add a small labelled set of current RSS headlines to measure real-world drift.
5. Deploy on Streamlit Community Cloud or another Python host with the API key as
   a server-side secret.

## Demo talking points

For a short portfolio video, show the topic selector, generate a live digest,
open one source, and point out the metadata under each card: whether article
extraction succeeded, which summary method ran, and whether classification came
from rules, the trained model, or the feed fallback. Those labels make the
engineering trade-offs visible instead of hiding them.
