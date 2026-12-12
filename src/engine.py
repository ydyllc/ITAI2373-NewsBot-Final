import numpy as np
from src.data_processing.data_validator import prepare, CATEGORIES
from src.data_processing.fixtures import fixture_data
from src.analysis.classifier import ArticleAnalyzer
from src.analysis.topic_modeler import TopicDiscoveryEngine
from src.analysis.sentiment_analyzer import analyze_sentiment
from src.language_models.embeddings import LanguageEngine, NeuralLanguageEngine
from src.multilingual.translator import MultilingualProcessor, NeuralMultilingualProcessor, parallel
from src.conversation.query_processor import ConversationalInterface
from src.personalization.recommender import recommend

class NewsBot2:
    def __init__(self, base, topics, language, multilingual, conversation):
        self.base, self.topics, self.language = base, topics, language
        self.multilingual, self.conversation = multilingual, conversation
    def analyze(self, title, content, source_language=None):
        title = "" if title is None else str(title).strip()
        content = "" if content is None else str(content).strip()
        original = (title+" "+content).strip()
        if not original: raise ValueError("Article cannot be empty")
        lang = source_language or self.multilingual.detect_language(original)
        if lang != "en":
            title = self.multilingual.translate(title, lang) if title.strip() else ""
            content = self.multilingual.translate(content, lang) if content.strip() else ""
        result = self.base.process_article(title, content)
        result.update({"original_text":original, "language":lang,
                       "topics":{m:self.topics.transform(result["processed_text"], m) for m in self.topics.models},
                       "summary":self.language.summarize(content if content and title and content.lower().startswith(title.lower()) else result["full_text"])})
        return result
    def query(self, text): return self.conversation.process(text)

def build(frame,mode='Synthetic demo',neural=False):
    frame=prepare(frame)
    topics=TopicDiscoveryEngine(n_topics=6 if len(frame)<100 else 8).fit(frame.full_text_processed.tolist())
    for method,matrix in topics.distributions.items(): frame[method+'_topic']=np.where(matrix.sum(axis=1)>0,matrix.argmax(axis=1),-1)
    lang=NeuralLanguageEngine() if neural else LanguageEngine()
    lang.index(frame)
    mt=NeuralMultilingualProcessor() if neural else MultilingualProcessor()
    return frame,ArticleAnalyzer(frame,mode),topics,lang,mt

def session_engine(parts):
    frame,base,topics,lang,mt=parts
    return NewsBot2(base,topics,lang,mt,ConversationalInterface(lang,topics))
