"""On-demand BBC RSS research prototype. No scraping or model retraining."""
from collections import Counter
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from urllib.parse import urlsplit
from urllib.request import Request, build_opener, HTTPRedirectHandler
import xml.etree.ElementTree as ET
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
import re

FEEDS={name:f'https://feeds.bbci.co.uk/news/{path}/rss.xml' for name,path in [('World','world'),('Business','business'),('Technology','technology')]}
MAX_BYTES=2_000_000
class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs): return None
class Plain(HTMLParser):
    def __init__(self): super().__init__(convert_charrefs=True); self.parts=[]
    def handle_data(self,data): self.parts.append(data)
def plain(value):
    parser=Plain(); parser.feed(value or ''); return ' '.join(' '.join(parser.parts).split())[:2000]
def parse_feed(data,section):
    if len(data)>MAX_BYTES: raise ValueError('Oversized feed')
    text=data.decode('utf-8-sig')
    if '<!DOCTYPE' in text.upper() or '<!ENTITY' in text.upper(): raise ValueError('Unsupported XML declarations')
    root=ET.fromstring(text); rows=[]
    for item in root.findall('./channel/item')[:100]:
        title=plain(item.findtext('title')); link=(item.findtext('link') or '').strip(); host=urlsplit(link)
        if not title or host.scheme!='https' or host.hostname not in {'www.bbc.com','www.bbc.co.uk','bbc.com','bbc.co.uk'} or host.username or host.password: continue
        try:
            parsed=parsedate_to_datetime(item.findtext('pubDate')) if item.findtext('pubDate') else None
            date=parsed.astimezone(timezone.utc).isoformat() if parsed and parsed.tzinfo else None
        except (ValueError,TypeError,OverflowError): date=None
        rows.append(dict(title=title,content=plain(item.findtext('description')),url=link,date=date,source='BBC News',section=section))
    return rows

def fetch_feeds(sections):
    rows=[]; errors={}; opener=build_opener(NoRedirect())
    for section in dict.fromkeys(sections):
        if section not in FEEDS: raise ValueError('Unknown feed')
        try:
            with opener.open(Request(FEEDS[section],headers={'User-Agent':'NewsBot-ITAI2373 educational RSS reader/2.0'}),timeout=8) as response:
                rows.extend(parse_feed(response.read(MAX_BYTES+1),section))
        except Exception as exc: errors[section]=str(exc)
    frame=pd.DataFrame(rows,columns=['title','content','url','date','source','section']).drop_duplicates('url').drop_duplicates('title').reset_index(drop=True)
    return frame,errors

def enrich(frame,engine):
    rows=[]
    for row in frame.head(60).to_dict('records'):
        try:
            result=engine.analyze(row['title'],row['content'],'en')
            rows.append({**row,'category':result['category'],'sentiment':result['sentiment']['label'],'summary':result['summary']['summary'],'entities':', '.join(x['text'] for x in result['entities']),'analysis_error':''})
        except Exception as exc: rows.append({**row,'analysis_error':str(exc)})
    return pd.DataFrame(rows)

def term_sets(texts):
    return [set(w for w in re.findall(r'[a-z]{3,}',str(t).lower()) if w not in ENGLISH_STOP_WORDS and w not in {'said','says','news','bbc','new','year','years'}) for t in texts]
def counts(sets): return Counter(w for s in sets for w in s)
def compare_terms(recent,baseline,minimum=5):
    a,b=term_sets(recent),term_sets(baseline)
    cols=['term','recent_documents','baseline_documents','recent_pct','baseline_pct','difference_pp']
    if min(len(a),len(b))<minimum: return pd.DataFrame(columns=cols)
    ac,bc=counts(a),counts(b); rows=[]
    for term,n in ac.items():
        if n<2: continue
        ap=100*n/len(a); bp=100*bc[term]/len(b)
        rows.append(dict(term=term,recent_documents=n,baseline_documents=bc[term],recent_pct=ap,baseline_pct=bp,difference_pp=ap-bp))
    return pd.DataFrame(rows,columns=cols).sort_values(['difference_pp','recent_documents','term'],ascending=[False,False,True]).reset_index(drop=True)
def date_windows(frame,now=None):
    now=pd.Timestamp(now or datetime.now(timezone.utc)); dates=pd.to_datetime(frame.date,utc=True,errors='coerce')
    return frame[(dates>now-pd.Timedelta(days=2)) & (dates<=now)],frame[(dates>now-pd.Timedelta(days=7)) & (dates<=now-pd.Timedelta(days=2))]
def frequent_terms(titles):
    c=counts(term_sets(titles)); return pd.DataFrame(c.most_common(15),columns=['term','documents'])
