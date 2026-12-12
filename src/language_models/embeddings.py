import re
import numpy as np
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from .summarizer import lead_summary

class LanguageEngine:
    def index(self,frame):
        self.frame=frame.reset_index(drop=True).copy(); self.vec=TfidfVectorizer(stop_words='english',ngram_range=(1,2),min_df=1,max_features=50000); self.X=self.vec.fit_transform(self.frame.full_text); self.svd=TruncatedSVD(n_components=min(64, self.X.shape[0]-1, self.X.shape[1]-1),random_state=42); self.vectors=normalize(self.svd.fit_transform(self.X))
    def search(self,query,k=5,frame=None):
        if not query.strip(): raise ValueError('Empty query')
        ids=np.arange(len(self.frame)) if frame is None else np.flatnonzero(self.frame.article_id.isin(frame.article_id)); q=self.vec.transform([query]); scores=.7*(self.vectors[ids]@normalize(self.svd.transform(q))[0])+.3*(self.X[ids]@q.T).toarray().ravel(); order=np.argsort(-scores); order=order[scores[order]>.05][:k]; result=self.frame.iloc[ids[order]][['article_id','title','content','category','date','source']].copy(); result['similarity']=scores[order]; return result
    def summarize(self,text):
        return lead_summary(text)
    def generate(self,prompt,max_new_tokens=80): return 'Offline template: '+self.summarize(prompt.split(':',1)[-1])['summary']
    def expand_query(self,q): return ', '.join(w for w,_ in Counter(re.findall(r'\b[a-z]{4,}\b',' '.join(self.search(q,3).title).lower())).most_common(5) if w not in q.lower())
    def enhance(self,t): return self.summarize(t)

class NeuralLanguageEngine:
    """Chunk-aware semantic index; max passage similarity per article."""
    def __init__(self):
        import torch
        from sentence_transformers import SentenceTransformer
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.encoder = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', device=self.device)
        self.tokenizer = self.generator = None
    def index(self, frame):
        from src.utils.neural_utils import token_windows
        self.frame = frame.reset_index(drop=True).copy()
        limit = min(120, self.encoder.max_seq_length-8)
        passages, owners = [], []
        for i, text in enumerate(self.frame.full_text):
            chunks = token_windows(self.encoder.tokenizer, text, limit, min(20,limit-1)) or [str(text)]
            passages.extend(chunks); owners.extend([i]*len(chunks))
        self.owners = np.asarray(owners)
        self.vectors = self.encoder.encode(passages, batch_size=64 if self.device=='cuda' else 16, normalize_embeddings=True, show_progress_bar=True, convert_to_numpy=True)
    def search(self, query, k=5, frame=None):
        if not query.strip(): raise ValueError('Query must not be empty')
        indices = np.arange(len(self.frame)) if frame is None else np.flatnonzero(self.frame.article_id.isin(frame.article_id))
        q = self.encoder.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
        scores = np.full(len(self.frame), -np.inf)
        np.maximum.at(scores, self.owners, self.vectors @ q)
        ranked = indices[np.argsort(-scores[indices], kind='stable')]
        ranked = ranked[scores[ranked] > .25][:k]
        result = self.frame.iloc[ranked][['article_id','title','content','category','date','source']].copy()
        result['similarity'] = scores[ranked]
        return result
    def _load_generator(self):
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        if self.generator is None:
            name = 'google/flan-t5-small'
            self.tokenizer = AutoTokenizer.from_pretrained(name)
            self.generator = AutoModelForSeq2SeqLM.from_pretrained(name).to(self.device).eval()
    def generate(self, prompt, max_new_tokens=80):
        import torch
        self._load_generator()
        inputs = self.tokenizer(prompt, return_tensors='pt', truncation=True, max_length=512).to(self.device)
        with torch.inference_mode():
            out = self.generator.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, num_beams=2)
        return self.tokenizer.decode(out[0], skip_special_tokens=True)
    def summarize(self, text):
        return lead_summary(text)
    def summarize_experimental(self, text):
        """Original FLAN-T5 implementation, kept for explicit opt-in and audit."""
        from src.utils.neural_utils import token_windows
        if not text.strip(): raise ValueError('Text must not be empty')
        if len(text.split()) <= 45: return {'summary':text.strip(),'method':'short-source extractive','chunks':0}
        self._load_generator()
        chunks = token_windows(self.tokenizer, text, 400, 24)
        summaries = [self.generate('Summarize this news passage using only its facts: '+c, 80) for c in chunks]
        # Preserve coverage on long inputs: recursively reduce groups, rather than truncate a whole article.
        while len(summaries)>1:
            merged = token_windows(self.tokenizer, ' '.join(summaries), 400)
            if len(merged)>=len(summaries): break
            summaries = [self.generate('Combine these news summaries concisely using only their facts: '+c, 100) for c in merged]
        return {'summary':' '.join(summaries),'method':'FLAN-T5 chunked (experimental; review required)','chunks':len(chunks),'review_required':True}
    def expand_query(self, query):
        return self.generate('Give three related search terms for: '+query, 32)
    def enhance(self, text):
        return self.summarize(text)
