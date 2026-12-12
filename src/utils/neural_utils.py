"""Token-bounded windows for neural inference; no model dependency."""
def token_windows(tokenizer, text, limit, overlap=0):
    if limit < 1 or not 0 <= overlap < limit:
        raise ValueError('Invalid token window')
    tokens = tokenizer.encode(str(text), add_special_tokens=False, truncation=False)
    if not tokens:
        return []
    windows = []
    start = 0
    while start < len(tokens):
        end = min(start + limit, len(tokens))
        windows.append(tokenizer.decode(tokens[start:end], skip_special_tokens=True))
        if end == len(tokens):
            break
        start = end - overlap
    return windows
