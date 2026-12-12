import numpy as np
import pandas as pd
from .text_preprocessor import clean
from src.analysis.sentiment_analyzer import analyze_sentiment

CATEGORIES = ['Entertainment','Finance','Politics','Sports','Technology','Wellness']

def prepare(frame):
    """Check the prepared corpus; do not silently substitute synthetic data."""
    frame=frame.copy()
    required={'title','content','category','date'}
    if not required.issubset(frame): raise ValueError(f'Missing columns: {sorted(required-set(frame))}')
    if frame[['title','content','category']].isna().any().any(): raise ValueError('Missing required text or category')
    if 'source' not in frame: frame['source']='User supplied'
    for c in ['title','content','category']: frame[c]=frame[c].astype(str).str.strip()
    if (frame[['title','content']]=='').any().any(): raise ValueError('Empty title or content')
    if frame.duplicated(['title','content']).any(): raise ValueError('Duplicate title/content pairs')
    frame['date']=pd.to_datetime(frame.date,errors='raise')
    if frame.loc[frame.source.eq('HuffPost'),'date'].isna().any(): raise ValueError('Missing HuffPost date')
    if set(frame.category)!=set(CATEGORIES) or len(frame)<12: raise ValueError('Expected six NewsBot categories and at least 12 records')
    if 'article_id' not in frame: frame['article_id']=np.arange(1,len(frame)+1)
    if frame.article_id.duplicated().any() or frame.article_id.isna().any(): raise ValueError('Invalid article IDs')
    frame['full_text']=np.where(frame.source.eq('BBC'),frame.content,frame.title+' '+frame.content)
    frame['full_text_processed']=frame.full_text.map(clean)
    frame['full_sentiment']=frame.full_text.map(lambda t:analyze_sentiment(t)['compound'])
    frame['full_label']=frame.full_text.map(lambda t:analyze_sentiment(t)['label'])
    return frame.reset_index(drop=True)
