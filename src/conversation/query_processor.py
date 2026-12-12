import re
import pandas as pd

class ConversationalInterface:
    def __init__(self, language_engine, topic_engine):
        self.language = language_engine
        self.topics = topic_engine
        self.state = {}
        self.last_results = None
    def process(self, query):
        q = query.lower().strip()
        if not q: return {"intent":"unknown", "message":"Enter a news query."}
        if q in ["reset", "clear"]:
            self.state.clear(); self.last_results = None
            return {"intent":"reset", "message":"Filters cleared."}
        old_state = self.state.copy()
        for category in self.language.frame.category.unique():
            if re.search(r"\b"+re.escape(category.lower())+r"\b", q): self.state["category"] = category
        if re.search(r"\btech\b", q): self.state["category"] = "Technology"
        for label in ["positive","negative","neutral"]:
            if re.search(r"\b"+label+r"\b", q): self.state["sentiment"] = label
        frame = self.language.frame
        if "category" in self.state: frame = frame[frame.category == self.state["category"]]
        if "sentiment" in self.state: frame = frame[frame.full_label.str.lower() == self.state["sentiment"]]
        latest = pd.to_datetime(self.language.frame.date).max()
        if "this week" in q: self.state["days"] = 7
        if "this month" in q: self.state["days"] = 30
        if "days" in self.state: frame = frame[pd.to_datetime(frame.date) >= latest-pd.Timedelta(days=self.state["days"]-1)]
        if old_state != self.state: self.last_results = None
        note = f"Historical corpus through {latest.date() if pd.notna(latest) else 'unknown'}; filters: {self.state.copy()}. Undated records excluded from date filters."
        if "trend" in q:
            counts = frame.groupby("lda_topic").size().sort_values(ascending=False)
            return {"intent":"trends", "message":note, "topics":counts.to_dict()}
        if "summar" in q and self.last_results is not None and not self.last_results.empty and re.search(r"\b(it|that|them|these|first)\b",q):
            row = self.last_results.iloc[0]
            return {"intent":"summarize", "message":note, "article_id":str(row.article_id), "source":str(row.source), "source_text":row.content, **self.language.summarize(row.content if row.source=="BBC" else row.title+" "+row.content)}
        if "summar" in q and re.search(r"\b(it|that|them|these|first)\b",q):
            return {"intent":"clarify", "message":"Search for an article first."}
        if not re.search(r"\b(show|find|search|news|articles?|summarize|list)\b", q) and old_state == self.state:
            return {"intent":"unknown", "message":"Try a news search or trend query."}
        terms = re.sub(r"\b(show|me|find|search|news|articles?|positive|negative|neutral|technology|tech|finance|sports|politics|wellness|entertainment|this|week|month|list|about|for)\b", " ", q).strip()
        if not terms and self.state:
            results=frame.sort_values("date",ascending=False).head(5)[["article_id","title","content","category","date","source"]].copy()
        else: results = self.language.search(terms or query, frame=frame)
        self.last_results = results
        if "summar" in q and not results.empty:
            row=results.iloc[0]
            return {"intent":"summarize", "message":note, "article_id":str(row.article_id), "source":str(row.source), "source_text":row.content, **self.language.summarize(row.content if row.source=="BBC" else row.title+" "+row.content)}
        return {"intent":"search", "message":note if len(results) else note+" — No matching records.", "results":results.to_dict("records")}
