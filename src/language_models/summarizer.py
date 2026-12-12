"""Conservative news lead extraction, with no generated factual claims."""
import re

# A sentence boundary requires whitespace; decimals such as 3.7 are retained.
# Heuristic segmentation: some abbreviations/quotes may still be split.
def lead_summary(text, max_sentences=3, target_words=100):
    text = str(text).strip()
    if not text:
        raise ValueError('Text must not be empty')
    sentences = re.split(r'(?<=[.!?])\s+', text)
    selected = []
    for sentence in sentences:
        if not sentence.strip():
            continue
        if selected and (len(selected) >= max_sentences or len(' '.join(selected+[sentence]).split()) > target_words):
            break
        selected.append(sentence)
    # Retain a full first sentence even if it exceeds the soft word target.
    return {'summary':' '.join(selected), 'method':'Extractive lead (source wording)',
            'source_sentences':len(selected), 'review_required':True,
            'limitation':'Extracted source wording; may omit context and does not verify the source claims.'}
