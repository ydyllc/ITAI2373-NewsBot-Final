# Summarization quality refinement

## Design decision
Use a conservative news-lead extractor in both local and neural engine modes. Retain the first three source sentences, stopping at a soft 100-word target without truncating the first sentence. This leverages the inverted-pyramid structure common in news. Sentence splitting is heuristic, and extracted wording can still be misleading or incomplete; source claims are not independently verified. FLAN-T5 remains an explicitly experimental option in single-article analysis; its original outputs remain intact. Conversational summaries include source identity and original text. Batch exports include the summary method.

## Measured comparison
Six previously reviewed BBC references, same content and references as the two historical Colab runs. The evaluation script recomputed baseline ROUGE with matching ASCII tokenization, Porter stemming and unigram/LCS F1; all six stored baseline scores matched to within 1e-9. No new neural inference was performed.

| Metric | Historical FLAN-T5 | Extractive lead |
|---|---:|---:|
| ROUGE-1 F1 | 0.2835 | 0.3651 |
| ROUGE-L F1 | 0.2243 | 0.2777 |
| Mean output/input word ratio | 0.0748 | 0.2659 |

Qualitative review of the new extracts: BBC-96 retains Dent's win and final opponent; BBC-419 retains Mirza's title and opponent; BBC-1333 retains Sony's ranking and iPod comparison; BBC-1073 retains the worm disguise and network spread; BBC-236 retains the growth figure and forecast comparison; BBC-461 retains the penalty and bribery context. All six retain the primary event; this is a review of the existing fixtures used to inform the change, not a blinded independent evaluation. Longer extracts improve coverage at the cost of compression. No claim of improved FLAN-T5 weights or general-purpose accuracy is justified.

## Reproduction
From the package root, install pandas and nltk, then run `python evaluate_summarization.py`. Outputs: `results/summarization/comparison.csv`, `metrics.json`, `regression_tests.txt`. Run `python -m unittest -v test_summarization test_engine` in `NewsBot_Web_App/`. 18 local tests passed (8 new summarizer tests and 10 existing regression tests). The neural default-route test bypasses model initialization; it is not neural inference. The revised interface is syntax-checked, not live-tested. The original full-corpus tests and neural results refer to earlier versions.

Keep raw source articles, extracts, and private evaluation records out of the public repository unless redistribution is authorized.


**Public release note:** Original article-level evidence, raw archives, and generated source excerpts are retained in the private master; this release includes aggregate metrics, execution status and test results. Paths in historical notes refer to the original private package.

To rerun the comparison, use the private master containing `results/neural/summaries.csv` and the prepared corpus. From its root, run `python evaluate_summarization.py`. The public release alone contains aggregate evidence, not those source-level inputs.
