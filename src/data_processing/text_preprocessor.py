import re

def clean(t): return ' '.join(re.findall(r'\b[a-z]+\b',t.lower()))
