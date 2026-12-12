from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from src.data_processing.text_preprocessor import clean
from .sentiment_analyzer import analyze_sentiment
from .ner_extractor import known_entities, known_relations

class ArticleAnalyzer:
    def __init__(self,frame,mode):
        self.is_fixture=frame.source.eq('Synthetic fixture').all()
        self.model=(make_pipeline(TfidfVectorizer(ngram_range=(1,2)),MultinomialNB()) if self.is_fixture else make_pipeline(TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True,min_df=2,max_features=50000),LinearSVC(C=1.5,random_state=42))).fit(frame.full_text,frame.category)
        self.mode=mode
        try:
            import spacy
            self.nlp=spacy.load('en_core_web_sm')
        except (ImportError,OSError): self.nlp=None
    def process_article(self,title,content):
        from itertools import combinations
        text=(title+' '+content).strip()
        entities=[]; edges=set()
        if self.nlp is not None:
            doc=self.nlp(text)
            entities=[{'text':e.text,'label':e.label_} for e in doc.ents]
            for sent in doc.sents:
                names=sorted(set(e.text for e in sent.ents if e.label_ in {'PERSON','ORG','GPE','LOC'}))
                edges.update(combinations(names,2))
        relationships=[{'entity_a':a,'entity_b':b,'type':'sentence co-occurrence (not factual relation)'} for a,b in sorted(edges)]
        if self.nlp is None: entities=known_entities(text); relationships=known_relations(text)
        scores=self.model.predict_proba([text])[0] if self.is_fixture else self.model.decision_function([text])[0]
        return {'full_text':text,'processed_text':clean(text),'category':str(self.model.predict([text])[0]),'category_scores':dict(zip(self.model.classes_,map(float,scores))),'score_type':'NB probabilities (uncalibrated)' if self.is_fixture else 'LinearSVC decision margins (not probabilities)','sentiment':analyze_sentiment(text),'entities':entities,'relationships':relationships,'ner_status':'spaCy en_core_web_sm' if self.nlp is not None else 'Limited known-name matcher; statistical NER not available','base_mode':self.mode+('; TF-IDF/MultinomialNB' if self.is_fixture else '; TF-IDF/LinearSVC')+'; TextBlob sentiment'}
