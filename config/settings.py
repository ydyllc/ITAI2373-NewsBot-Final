"""Documented runtime defaults; engine defaults remain in the original classes."""
SEED = 42
CATEGORIES = ("Entertainment", "Finance", "Politics", "Sports", "Technology", "Wellness")
MODEL_IDS = {"retrieval":"sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "summary":"google/flan-t5-small", "es":"Helsinki-NLP/opus-mt-es-en", "fr":"Helsinki-NLP/opus-mt-fr-en", "ner":"en_core_web_sm"}
