"""Compare preserved Colab FLAN-T5 outputs with local extractive summaries.
ROUGE follows ASCII alphanumeric tokenization, Porter stemming (>3 chars),
and unigram/LCS F1; prior baseline recomputed to check comparability.
"""
import re, sys, json
from pathlib import Path
from collections import Counter
import pandas as pd
from nltk.stem import PorterStemmer
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'NewsBot_Web_App'))
from summarization import lead_summary
stemmer=PorterStemmer()
def tokens(s):
    return [stemmer.stem(w) if len(w)>3 else w for w in re.findall('[a-z0-9]+',s.lower())]
def f1(n,a,b):return 2*n/(a+b) if a+b else 0.0
def scores(ref,pred):
    a,b=tokens(ref),tokens(pred)
    common=sum((Counter(a)&Counter(b)).values())
    row=[0]*(len(b)+1)
    for x in a:
        prev=0
        for j,y in enumerate(b,1):
            old=row[j];row[j]=prev+1 if x==y else max(row[j],row[j-1]);prev=old
    return f1(common,len(a),len(b)),f1(row[-1],len(a),len(b))
def main():
    source=pd.read_csv(ROOT/'NewsBot_Web_App/data/newsbot_dataset.csv').set_index('article_id')
    baseline=pd.read_csv(ROOT/'results/neural/summaries.csv')
    output=[]
    for r in baseline.itertuples(index=False):
        text=source.at[r.article_id,'content'];result=lead_summary(text);pred=result['summary']
        old=scores(r.reference,r.summary);new=scores(r.reference,pred)
        assert all(abs(a-b)<1e-9 for a,b in zip(old,[r.rouge1,r.rougeL])), (r.article_id,old,r.rouge1,r.rougeL)
        assert pred==text.strip()[:len(pred)] or ' '.join(pred.split()) in ' '.join(text.split())
        output.append(dict(article_id=r.article_id,reference=r.reference,flan_summary=r.summary,extractive_summary=pred,flan_rouge1=old[0],extractive_rouge1=new[0],flan_rougeL=old[1],extractive_rougeL=new[1],flan_ratio=r.compression_ratio,extractive_ratio=len(pred.split())/len(text.split()),source_sentences=result['source_sentences']))
    d=pd.DataFrame(output);out=ROOT/'results/summarization_rerun';out.mkdir(parents=True,exist_ok=True);d.to_csv(out/'comparison.csv',index=False)
    metrics={'cases':len(d),'comparison':'Same six BBC reference fixtures; historical FLAN-T5 outputs versus new local extractive summaries. Baseline ROUGE reproduced exactly. Not an independent test or neural rerun.',**{k:float(d[k].mean()) for k in ['flan_rouge1','extractive_rouge1','flan_rougeL','extractive_rougeL','flan_ratio','extractive_ratio']}}
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2));print(json.dumps(metrics,indent=2));print(d[['article_id','extractive_summary']].to_string(index=False))
if __name__=='__main__':main()
