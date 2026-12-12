# Deploy NewsBot 2.0 (optional web application)

## Local run
From the repository root (Python 3.11 or 3.12 recommended):
```bash
python -m pip install -r requirements.txt
streamlit run NewsBot_Web_App/app.py
```
Default mode is the clearly labeled 48-record synthetic demo. Privately upload `newsbot_dataset.csv` from the private package, or follow the authorized dataset acquisition instructions in [data/README.md](../../data/README.md). Verify the dashboard shows 7,440 records (6,000 HuffPost; 1,440 BBC) when that CSV is loaded.

## Streamlit Community Cloud
1. Create or open the GitHub repository and upload the **contents** of the public release folder (including `src/`, `NewsBot_Web_App/` and `.gitignore`). Do not upload the private package.
2. Sign in at https://share.streamlit.io/ and create a new app from the GitHub repository. Select the branch you uploaded to (usually `main`) and enter `NewsBot_Web_App/app.py` as the main file path.
3. Use a supported Python version; the app-specific `requirements.txt` installs its local dependencies, including the spaCy English model. If a model download is blocked, review the build logs and do not claim statistical NER was available. The existing engine can fall back to a limited known-name matcher if spaCy weights are absent.
4. Open the live app and test dashboard, article analysis, batch analysis, Ask NewsBot, preferences, and downloads. Use the supplied CSV only with permission; do not publish or expose copyrighted articles or private results without authorization. A public demo without uploaded data uses synthetic fixtures, not the expanded corpus.
5. Save the live URL and capture screenshots of working features. If the real data is available only in your upload session, the instructor may need to upload their authorized copy to reproduce it. Do not describe a session-specific upload as persistent public access.

## Optional neural mode
For a local environment, install `requirements-neural.txt` at the repository root. MiniLM, MarianMT and experimental FLAN-T5 need internet access and sufficient memory. The default hosted requirements deliberately omit the heavier neural dependencies to reduce deployment risk. To offer hosted neural mode, add the optional dependencies to the deployment requirements and verify resource limits; neural Colab results do not establish that the hosted app runs. The live interface and post-refactor neural inference have not been executed in the current environment.
