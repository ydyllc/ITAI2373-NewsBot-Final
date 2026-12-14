# Technical documentation — repository edition
The modular engine (`src/engine.py`) orchestrates validation, cleaning, sentiment, classification, LDA/NMF, retrieval, translation, summarization and conversational state. The Streamlit UI invokes the same engine through a compatibility import. Offline mode uses TF-IDF/LSA and a limited fixture-only translator; optional neural mode uses MiniLM, MarianMT and experimental FLAN-T5. Statistical NER requires spaCy weights; otherwise a limited lexicon is used. The default lead summarizer retains source wording, and does not establish truth.

Architecture: input CSV → schema checks → feature processing → model/index construction → session-scoped queries and analysis → Streamlit displays and exports. Cached model resources are shared; conversation state is per session. Use trusted data only; deployment should not retain private uploads without authorization.

See [API reference](api_reference.md), [user guide](user_guide.md), [deployment](deployment_guide.md), [data instructions](../data/README.md), and [validation evidence](validation/NewsBot_Neural_Validation_Evidence_Review.md). This is Markdown technical documentation, not the separately required formatted academic PDF.

The live research extension (`src/research/live_news.py`) retrieves bounded, deduplicated BBC RSS snapshots and computes descriptive headline prevalence. The December 13 demonstration retrieved 88 unique entries and compared the snapshot to 7,440 historical records. See [live evidence](validation/live_deployment_evidence.md).
