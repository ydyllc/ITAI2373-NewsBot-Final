# Neural validation — results review

Source: user-uploaded Colab results archive, checked against the prepared corpus. All six stages report EXECUTED and all seven integration tests report PASS. The corpus SHA-256 matches the bundled CSV. These are reported Colab outputs, not an independent local neural rerun.

- MiniLM indexed 7,440 articles / 13,798 passages, dimension 384. Known-item hit@5: 10/14 vs 2/14 for TF-IDF/LSA; MRR 0.6071 vs 0.0595 (top-five truncated rank). Cross-language target hits: 1/2. Small authored queries, not exhaustive relevance judgments.
- FLAN-T5: six BBC cases, mean ROUGE-1 0.2835 and ROUGE-L 0.2243; output/input word ratio 0.0748. The assistant reviewed each output against the original article; see `summary_review.csv`. Only one output clearly captures the main fact, four are incomplete or ambiguous, one has a material factual error. Keep raw outputs intact. Recommended next step: label generative summaries experimental, link to the source, and offer extractive summaries as a default until additional evaluation. This recommendation is not a newly tested model improvement.
- MarianMT: Spanish BLEU 55.98 / chrF 79.93; French BLEU 57.82 / chrF 77.77; detection 12/12. Small authored fixtures, not general translation accuracy.
- spaCy: 56,712 mentions and 13,694 unique sentence-level co-occurrence edges across 7,440 records. Fixture NER P/R/F1 0.9231; co-occurrence P 0.8571, R 1.0, F1 0.9231. Trump Tower misclassified as PERSON; co-occurrence does not prove factual relationships. Six fixtures only.
- Reported stage times sum to 204.083 seconds (excludes dependency installation; hardware not recorded in this archive).

The source article CSVs and extracted entity information are included for private project use; verify redistribution rights before making them public. Live Streamlit deployment is still unverified.

## Repeat Colab run — comparison and reproducibility

Evidence: `NewsBot_Neural_Results.zip` (first run) and `2NewsBot_Neural_Results.zip` (repeat run), both generated using the pre-update validation workflow. Both archives report six EXECUTED stages and seven PASS integration tests. Both dataset checksums match `NewsBot_Web_App/data/newsbot_dataset.csv` in `NewsBot_Validated_Project.zip`: `c8ddcb94bd01fab4fbedf4fda5d356e744d53c0f6b2aacaff79adeb40f40c252`.

All reported metrics are identical (`metrics.json` is byte-identical). Retrieval, summaries, translations, entity mentions, query expansion and integration test CSV/text outputs are also byte-identical. NER fixture sets and the multiset of 13,694 entity-edge rows are unchanged despite serialization/ordering differences. This supports repeatability on the same corpus and fixtures, not external generalization or a test of the updated master package.

| Stage | First run (s) | Repeat run (s) |
|---|---:|---:|
| Preflight | 0.033 | 0.032 |
| MiniLM | 65.484 | 71.551 |
| FLAN-T5 | 14.632 | 13.732 |
| MarianMT | 14.903 | 12.050 |
| spaCy NER | 94.207 | 94.357 |
| Integration | 14.824 | 14.847 |
| Total | 204.083 | 206.569 |

Repeat run was 2.486 seconds longer (about 1.22%). Hardware and dependency-installation time are not recorded; do not claim a speed improvement. The FLAN-T5 quality issues remain unchanged. No new summarization fix or live Streamlit deployment was tested. Preserve raw archives separately. The updated master ZIP has not been modified by this review.


**Public release note:** Original article-level evidence, raw archives, and generated source excerpts are retained in the private master; this release includes aggregate metrics, execution status and test results. Paths in historical notes refer to the original private package.
