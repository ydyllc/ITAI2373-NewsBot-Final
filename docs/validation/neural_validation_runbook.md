# Neural model validation — reproduction guide
The two original Colab runs used the same 7,440-record corpus and pre-refinement workflow. Their aggregate evidence is in [results](../../results/README.md) and the [evidence review](NewsBot_Neural_Validation_Evidence_Review.md). Neither run tested the subsequent extractive-default or modular refactor. Earlier local attempts were blocked by missing pretrained weights; those blocker logs remain private.

Use the private master ZIP (containing the prepared data) with `notebooks/07_NewsBot_Neural_Validation.ipynb` in Colab, or prepare the authorized dataset using [data instructions](../../data/README.md) and run the following locally from the root:
```bash
python -m pip install -r requirements-neural.txt
python neural_validate.py
```
A GPU is recommended, not required. The script indexes MiniLM passages and evaluates 14 authored retrieval queries, six FLAN-T5 summaries, 12 MarianMT translations, six NER fixtures and seven behavioral checks. It writes to `results/neural_rerun/`, not the historical result directories. `EXECUTED` means inference ran, not that quality was established; `BLOCKED` or `FAILED` should be reported explicitly. The default integration summary is now extractive; the standalone FLAN-T5 comparison still calls the experimental model. Review output against source data. Do not publish raw per-article outputs without permission.
