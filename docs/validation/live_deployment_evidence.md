# Live deployment evidence — December 13, 2026

Application: https://newsbot-intelligence-2.streamlit.app/  
Repository: https://github.com/ydyllc/ITAI2373-NewsBot-Final

Source: screenshots supplied by Raymond Newton during the deployed application demonstration. The tables below are transcribed aggregates, not a new independent execution or raw feed export.

- Streamlit dashboard and spaCy English model loaded. Hosted demonstration used the lightweight local engine; neural evaluation was performed in two Colab runs.
- World, Business and Technology BBC RSS feeds returned 88 unique entries with publication timestamps and source links.
- Analysis table and category/sentiment charts rendered. The analysis button caps processing at 60 entries; the initial demonstration used synthetic training records, so classifications are illustrative, not measured live-news accuracy.
- Emerging terms compared 32 entries from the last 48 hours and 41 entries from the preceding 2–7 days. Christmas: 5/32 vs 2/41, +10.747 percentage points. The comparisons measure headline document prevalence.
- The uploaded 7,440-record archive enabled the current-versus-historical comparison across all 88 current entries. NVIDIA: 3/88 versus 0/7,440 (+3.4091 percentage points); Tech: 4/88 versus 59/7,440 (+3.7524 points).
- A missing PyTorch dependency was addressed in the hosted requirements. CPU throttling during neural initialization motivated using local mode on the hosted platform. Colab provides the reported neural evaluation results.
- Local research regression suite: 28/28 (10 new + 18 existing). Earlier real-corpus integration checks: 16/16. The suites overlap and must not be added as independent results.

## Interpretation
The snapshot contains feed headlines/descriptions, not full articles. Feed selection, dates, seasonality and archive sampling confound historical comparison. Zero archive mentions do not prove absence in all historical news. No continuous streaming, predictive forecasting or fact-checking is claimed. The public app starts in labeled synthetic mode; authorized archive uploads are session-specific. Instructor determines bonus points.

Aggregate tables: [historical comparison](../../results/live_demo/historical_comparison.csv), [emerging terms](../../results/live_demo/emerging_terms.csv). Neural evidence: [original Colab runs](NewsBot_Neural_Validation_Evidence_Review.md).
