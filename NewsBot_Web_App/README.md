# NewsBot Intelligence System 2.0 — expanded corpus web application

ITAI 2373 | Raymond Newton

## Run locally
From repository root, install `python -m pip install -r requirements.txt`, then `streamlit run NewsBot_Web_App/app.py`. Keep the `src/` directory alongside `NewsBot_Web_App/`. The optional private working copy of `data/newsbot_dataset.csv` contains 7,440 real records from the uploaded HuffPost and BBC archives. If the file is absent, upload the prepared CSV in the sidebar; otherwise the explicitly labeled 48-record synthetic demo loads.

## Corpus and methodology
HuffPost: 6,000 headline/short-description records (original 2,000 plus 4,000 additional), stratified using seed 42; BBC: 1,440 deduplicated labeled full-text records. BBC's display titles are derived 12-word excerpts, not authenticated headlines; dates and URLs are unavailable and left blank. Source-specific IDs are preserved. BBC business maps to Finance, sport to Sports, tech to Technology. BBC unlabeled competition test records and sample solution are excluded. No missing text/category values or duplicate IDs/title-content pairs remain. Do not treat the historical corpus as live news.

## Deployment
Use a public or instructor-accessible GitHub repository with the code, then point Streamlit Community Cloud at `NewsBot_Web_App/app.py` (or `app.py` if this directory is the repository root). Put the dependencies file beside the entry point. Only publish source article data if authorized under the datasets' terms; `.gitignore` intentionally excludes the prepared CSV files. Otherwise supply the CSV using the upload control at demonstration time, or arrange authorized private data access. Test the live URL and capture screenshots. The UI was syntax-checked, not rendered in the offline environment. Do not present a temporary or synthetic-only deployment as validated real-data access.

## Model behavior
Local mode fits TF-IDF + LinearSVC on the full real corpus for deployment; the separate validation script excludes the 400 HuffPost and 288 BBC holdouts for performance evaluation. Decision margins are not probabilities. Synthetic mode retains NB. LDA and NMF identify topics, TF-IDF/LSA retrieves records, TextBlob estimates sentiment, and extractive summaries select sentences. Known-name fallback is limited to a curated lexicon; spaCy statistical NER is used when installed. Co-occurrence edges do not establish factual relationships. Offline translation is fixture-only; neural mode requires optional packages and downloads and was validated in two prior Colab runs; this refactor has not rerun neural inference. See `../results/metrics.json` and `../results/engine_metrics.json` for measured results.

## Tests
from repository root: `python -m unittest -v tests.test_engine tests.test_summarization` (18 regression tests); `python -m tests.test_real` (16 real-corpus integration checks). The latter requires the prepared data CSV. Personalization is rule-based category/sentiment/keyword filtering, not a trained recommender.

Sources: Kaggle rmisra/news-category-dataset (HuffPost), learn-ai-bbc (BBC competition files); user-provided archives. AI assistance: code drafting, debugging, test generation and execution, and documentation; student review and attribution required.

## Summarization update
Extractive lead summaries are now the default for both local and neural modes. Single-article analysis optionally generates the original FLAN-T5 experimental summary for comparison. Review against displayed source text. See `../docs/validation/summarization_evaluation.md`; the previous Colab neural results apply to the pre-update workflow. The updated interface is not live-tested.
