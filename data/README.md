# Data acquisition and reproduction
- HuffPost: https://www.kaggle.com/datasets/rmisra/news-category-dataset (archive contains `News_Category_Dataset_v3.json`).
- BBC: https://www.kaggle.com/competitions/learn-ai-bbc/data (archive contains `BBC News Train.csv` and `BBC News Test.csv`). Accept applicable terms.
- Name the authorized downloads `Huffingtonpostdataset.zip` and `learn-ai-bbc.zip`, put them in `data/raw/`, and from repository root run `python validate.py data/raw`. This prepares `NewsBot_Web_App/data/newsbot_dataset.csv` (7,440) and `newsbot_original_2000.csv` (2,000), and writes new metrics in `results/local_rerun/`.
- Expected expanded corpus checksum: `c8ddcb94bd01fab4fbedf4fda5d356e744d53c0f6b2aacaff79adeb40f40c252` (exact CSV serialization may vary with versions). 6,000 HuffPost and 1,440 BBC. BBC dates and URLs unavailable; display titles are text excerpts.
- Do not publish article text, archives, row-level model results or entity exports without permission. The public app uses a clearly labeled 48-record synthetic demo until a prepared CSV is supplied privately.
