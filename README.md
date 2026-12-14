# NewsBot Intelligence System 2.0
**Raymond Newton | ITAI 2373 — Natural Language Processing**

NewsBot is a multi-source historical news intelligence prototype for classification, topic discovery, sentiment, entity inspection, multilingual analysis and conversational retrieval. The extra-credit Streamlit interface adds batch analysis, visualization, export and rule-based personalization. The experimental RSS research page adds on-demand BBC News snapshots and descriptive headline-term comparisons. It is not a continuous news monitor, forecast, or fact checker.

## From midterm to final
| Metric | Result |
|---|---:|
| Original HuffPost corpus | 2,000 |
| Expanded corpus | 7,440 (6,000 HuffPost + 1,440 BBC) |
| Historical midterm holdout accuracy | 74.25% |
| Expanded LinearSVC HuffPost holdout | 77.75% (400 records) |
| Expanded LinearSVC BBC holdout | 96.88% (288 records) |
| MiniLM known-item Hit@5 | 10/14 vs 2/14 TF-IDF/LSA |
| MiniLM MRR (top-five truncated) | 0.6071 vs 0.0595 |
| Spanish / French BLEU | 55.98 / 57.82 |
| spaCy fixture NER F1 | 92.31% |
| Extractive summary ROUGE-1 | 36.51% vs FLAN-T5 28.35% |
| Original Colab neural integration | 7/7 in two runs |

The expanded two-candidate experiment's original-sample baseline was 70.00%; the historical 74.25% came from a different candidate search. The same HuffPost holdout was retained, but is a reused benchmark, not a new external test. BBC is longer-form and lacks Wellness and dates. Small authored neural fixtures are not generalization benchmarks. Extractive summaries captured the main event in six reviewed cases; FLAN-T5 remains experimental after one material factual error. The two Colab runs preceded the summary and modular refactors.

## Quick start
Use Python 3.11 or 3.12 in a virtual environment. From repository root:
```bash
python -m pip install -r requirements.txt
python -m unittest tests.test_engine tests.test_summarization -v
streamlit run NewsBot_Web_App/app.py
```
Default is a labeled synthetic demo. For real data, privately upload the prepared CSV in the app or generate it using [data instructions](data/README.md). The full corpus is not distributed publicly.

Optional neural dependencies: `python -m pip install -r requirements-neural.txt`. Then run `python neural_validate.py` after preparing the data; writes new evidence in `results/neural_rerun/`. The historical Colab notebook is in `notebooks/`. Do not mistake successful inference for quality.

## Repository map
- `src/` — modular Python NLP engine; `src/engine.py` integrates components.
- `notebooks/` — historical project and validation notebooks (outputs removed for public release) and seven synthetic walkthroughs.
- `tests/` — synthetic regression tests and real-corpus integration script.
- `data/` — authorized dataset preparation instructions.
- `results/` — aggregate classical and neural validation evidence; raw per-record outputs remain private.
- `docs/` — [architecture](docs/technical_documentation.md), [Python API](docs/api_reference.md), [user guide](docs/user_guide.md), [deployment](docs/deployment_guide.md), [neural evidence](docs/validation/NewsBot_Neural_Validation_Evidence_Review.md) and [summary evaluation](docs/validation/summarization_evaluation.md).
- `NewsBot_Web_App/` — extra-credit Streamlit app. `reports/` — final academic PDFs; `presentation/` — presentation materials.

## Current repository verification
The modular refactor passed **18/18 regression and summarization tests** and **16/16 real-corpus integration checks**. See [refactor verification](docs/validation/repository_refactor.md). The public notebooks have had saved outputs removed; prior measured aggregate evidence and charts remain in `results/`. The research extension passed 28/28 local regression tests (including 18 prior tests). See the [live deployment evidence](docs/validation/live_deployment_evidence.md).

## Extra credit
Live application: [NewsBot Intelligence 2.0](https://newsbot-intelligence-2.streamlit.app/). Deployment entry: `NewsBot_Web_App/app.py`. The December 13 demonstration retrieved 88 unique BBC RSS entries across three feeds, displayed live analysis charts and emerging terms, and compared the current snapshot against the 7,440-record historical archive. See [research extension notes](docs/research_extensions.md), [live evidence](docs/validation/live_deployment_evidence.md) and [deployment instructions](docs/deployment_guide.md). Personalization is rule-based. Hosted demonstrations use the local engine; the neural evaluation is recorded in Colab. Bonus awards are at instructor discretion.

## Academic reports
- [Technical documentation](reports/FP_TechnicalDoc_RaymondNewton_Independent_ITAI2373.pdf)
- [Executive summary](reports/FP_ExecutiveSummary_RaymondNewton_Independent_ITAI2373.pdf)
- [Reflective journal](reports/FP_ReflectiveJournal_Independent_ITAI2373.pdf)

## Limitations and attribution
Historical HuffPost and BBC sources have different lengths, dates and category coverage. Sentiment is an estimate, SVC margins are not probabilities, and entity co-occurrence does not prove a relationship. Offline translation is fixture-only; full neural models require downloads. See [AI assistance](AI_usage_log.md), [contributions](docs/individual_contributions.md), and source links in [data](data/README.md).
