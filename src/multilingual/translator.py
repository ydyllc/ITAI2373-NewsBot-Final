import re
import pandas as pd
from src.analysis.sentiment_analyzer import analyze_sentiment

parallel=[('en','The city announced a new public transportation plan to improve access.','The city announced a new public transportation plan to improve access.'),('es','La ciudad anunció un nuevo plan de transporte público para mejorar el acceso.','The city announced a new public transportation plan to improve access.'),('fr','La ville a annoncé un nouveau plan de transport public pour améliorer les déplacements.','The city announced a new public transportation plan to improve travel.'),('es','Los investigadores desarrollaron un nuevo sistema de inteligencia artificial.','Researchers developed a new artificial intelligence system.'),('fr','Les chercheurs ont développé un nouveau système informatique.','Researchers developed a new computer system.')]

class MultilingualProcessor:
    def __init__(self): self.fixtures={(l,t):e for l,t,e in parallel}
    def detect_language(self,text):
        words=set(re.findall(r'\w+',text.lower())); markers={'es':{'los','una','un','para','el','ciudad','investigadores','anunció','público'},'fr':{'les','des','une','pour','ville','chercheurs','annoncé','nouveau','déplacements'},'en':{'the','a','an','and','to','of','for','in','with','new','researchers'}}; scores={k:len(words&v) for k,v in markers.items()}; best=max(scores,key=scores.get); return best if scores[best]>0 and list(scores.values()).count(scores[best])==1 else 'unknown'
    def translate(self,text,source=None):
        if not text.strip(): return ''
        source=source or self.detect_language(text)
        if source=='en': return text
        if (source,text.strip()) not in self.fixtures: raise ValueError('Offline translation unavailable for unseen or unsupported text')
        return self.fixtures[source,text.strip()]
    def compare(self,records):
        return pd.DataFrame([{'language':self.detect_language(t),'original':t,'english':self.translate(t),'sentiment':analyze_sentiment(self.translate(t))['compound'],'method':'fixture lookup / English passthrough'} for t in records])

class NeuralMultilingualProcessor:
    models = {"es": "Helsinki-NLP/opus-mt-es-en", "fr": "Helsinki-NLP/opus-mt-fr-en"}
    def __init__(self):
        import torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.cache = {}
    def detect_language(self, text):
        from langdetect import detect, DetectorFactory, LangDetectException
        DetectorFactory.seed = 42
        try: return detect(text)
        except LangDetectException: return "unknown"
    def translate(self, text, source=None):
        source = source or self.detect_language(text)
        if source == "en": return text
        if source not in self.models: raise ValueError(f"Unsupported source language: {source}")
        import torch
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        if source not in self.cache:
            name = self.models[source]
            self.cache[source] = (AutoTokenizer.from_pretrained(name), AutoModelForSeq2SeqLM.from_pretrained(name).to(self.device).eval())
        tokenizer, model = self.cache[source]
        tokens = tokenizer(text, add_special_tokens=False)["input_ids"]
        chunks = [tokenizer.decode(tokens[i:i+400], skip_special_tokens=True) for i in range(0,len(tokens),400)]
        translated = []
        for chunk in chunks:
            inputs = tokenizer(chunk, return_tensors="pt", truncation=True, max_length=512).to(self.device)
            with torch.inference_mode(): result = model.generate(**inputs, max_new_tokens=512)
            translated.append(tokenizer.decode(result[0], skip_special_tokens=True))
        return " ".join(translated)
    def compare(self, records):
        rows = []
        for text in records:
            lang = self.detect_language(text)
            english = self.translate(text, lang)
            rows.append({"language":lang,"original":text,"english":english,"sentiment":analyze_sentiment(english)["compound"]})
        return pd.DataFrame(rows)
