"""Real-data neural validation. No synthetic predictions or automatic fallback."""
import sys, json, time, hashlib, traceback, argparse, os
from pathlib import Path
from collections import Counter
from itertools import combinations
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'NewsBot_Web_App'))
from neural_utils import token_windows
from engine import NeuralLanguageEngine, NeuralMultilingualProcessor, LanguageEngine, ArticleAnalyzer, TopicDiscoveryEngine, NewsBot2, ConversationalInterface, prepare
OUT=Path(os.environ.get('NEWSBOT_NEURAL_OUT',str(ROOT/'results'/'neural_rerun'))); OUT.mkdir(parents=True,exist_ok=True)
DATA=ROOT/'NewsBot_Web_App/data/newsbot_dataset.csv'
QUERIES=[('BBC-96','American tennis player defeats an Argentine opponent in Adelaide'),('BBC-419','First Indian woman to take a WTA singles championship'),('BBC-1333','Portable Sony gaming console leads British gadget rankings'),('BBC-1073','Malware disguised as a falling blocks computer game'),('BBC-236','Household purchases drive American third quarter economic expansion'),('BBC-461','American agricultural company penalized for corrupt payment in Indonesia'),('BBC-1570','British pupils participate in a practice national election'),('BBC-355','Actor raises support for rebuilding a Belfast stage venue'),('HP-15235','Patriots quarterback responds to broadcaster insulting his child'),('HP-138160','Consumer borrowing can prevent approval for a home loan'),('HP-191060','How to stay encouraged during a long employment hunt'),('HP-155129','Sturridge scores the decisive goal against Manchester United'),('BBC-419','Primera tenista india en ganar un título individual de la WTA'),('BBC-1073','Un virus informatique déguisé en jeu de blocs')]
SUMMARIES={'BBC-96':'Taylor Dent reached the Adelaide final after defeating Juan Ignacio Chela 6-1, 6-1 and will face Joachim Johansson.', 'BBC-419':'Sania Mirza became the first Indian player to win a WTA singles title, beating Alyona Bondarenko in Hyderabad.', 'BBC-1333':'Stuff magazine ranked Sony’s portable PlayStation as its top UK gadget for 2005, ahead of the iPod.', 'BBC-1073':'The Cellery worm infects Windows computers while presenting users with a playable Tetris-like game and searches nearby networks for victims.', 'BBC-236':'US annualized economic growth accelerated to 3.7% in the third quarter, supported by consumer spending but below forecasts.', 'BBC-461':'Monsanto agreed to a $1.5 million fine after an employee bribed an Indonesian official to avoid environmental studies.'}
MT=[('es','La ciudad aprobó un nuevo plan de transporte público.','The city approved a new public transportation plan.'),('es','Los investigadores desarrollaron un nuevo sistema de inteligencia artificial.','Researchers developed a new artificial intelligence system.'),('es','El banco central no aumentó los tipos de interés.','The central bank did not raise interest rates.'),('es','El equipo ganó el partido por tres goles a uno.','The team won the match by three goals to one.'),('es','La empresa anunció una inversión de cinco millones de dólares.','The company announced an investment of five million dollars.'),('es','Los médicos recomiendan hacer ejercicio regularmente.','Doctors recommend exercising regularly.'),('fr','Le gouvernement a annoncé une nouvelle politique de santé.','The government announced a new health policy.'),('fr','Les chercheurs ont développé un nouveau système informatique.','Researchers developed a new computer system.'),('fr','La banque centrale n’a pas augmenté les taux d’intérêt.','The central bank did not raise interest rates.'),('fr','L’équipe a remporté le match par trois buts à un.','The team won the match by three goals to one.'),('fr','La société a annoncé un investissement de cinq millions de dollars.','The company announced an investment of five million dollars.'),('fr','Les médecins recommandent de faire régulièrement de l’exercice.','Doctors recommend exercising regularly.')]
NER=[('Microsoft opened an office in London.',[('Microsoft','ORG'),('London','GPE')]),('Apple hired Maria Garcia in New York.',[('Apple','ORG'),('Maria Garcia','PERSON'),('New York','GPE')]),('Barack Obama visited France.',[('Barack Obama','PERSON'),('France','GPE')]),('Google announced a partnership with IBM.',[('Google','ORG'),('IBM','ORG')]),('Microsoft announced a product. London hosted a festival.',[('Microsoft','ORG'),('London','GPE')]),('Donald Trump visited Trump Tower.',[('Donald Trump','PERSON'),('Trump Tower','FAC')])]
checks=[]; metrics={}; shared={}
def save():
    pd.DataFrame(checks).to_csv(OUT/'status.csv',index=False)
    (OUT/'metrics.json').write_text(json.dumps(metrics,indent=2,default=str))
def run(name,fn):
    t=time.perf_counter()
    try:
        result=fn(); metrics[name]=result; status='EXECUTED'; detail='See outputs; execution is not a quality guarantee.'
    except Exception as e:
        status='BLOCKED' if isinstance(e,(ImportError,OSError,ConnectionError)) else 'FAILED'; detail=f'{type(e).__name__}: {e}'; (OUT/(name+'_error.txt')).write_text(traceback.format_exc())
    checks.append(dict(stage=name,status=status,seconds=round(time.perf_counter()-t,3),detail=detail)); save(); print(checks[-1],flush=True)
def preflight():
    assert len(raw)==7440 and raw.article_id.is_unique and not raw[['title','content','category']].isna().any().any()
    assert set(x[0] for x in QUERIES)<=set(raw.article_id) and set(SUMMARIES)<=set(raw.article_id)
    class TestTokenizer:
        def encode(self,t,**kw): return t.split()
        def decode(self,t,**kw): return ' '.join(t)
    assert token_windows(TestTokenizer(),'a b c d e f',3,1)==['a b c','c d e','e f']
    assert token_windows(TestTokenizer(),' ',3)==[]
    return {'records':len(raw),'dataset_sha256':hashlib.sha256(DATA.read_bytes()).hexdigest(),'query_fixtures':len(QUERIES),'summary_references':len(SUMMARIES),'translation_fixtures':len(MT),'ner_fixtures':len(NER),'source_counts':raw.source.value_counts().to_dict()}
def retrieval():
    frame=shared['frame']; lang=NeuralLanguageEngine(); lang.index(frame); shared['lang']=lang
    assert len(lang.vectors)==len(lang.owners) and len(set(lang.owners))==len(frame) and np.isfinite(lang.vectors).all()
    assert np.allclose(np.linalg.norm(lang.vectors,axis=1),1,atol=.001)
    lexical=LanguageEngine(); lexical.index(frame); rows=[]
    for target,q in QUERIES:
        for name,engine in [('MiniLM',lang),('TFIDF_LSA',lexical)]:
            found=engine.search(q,5); ids=found.article_id.tolist(); rank=ids.index(target)+1 if target in ids else 0
            rows.append(dict(model=name,query=q,target_id=target,rank=rank,hit_at_5=int(rank>0),reciprocal_rank=1/rank if rank else 0,returned_ids='|'.join(ids)))
    d=pd.DataFrame(rows); d.to_csv(OUT/'retrieval.csv',index=False)
    return {'articles':len(frame),'passages':len(lang.vectors),'dimension':lang.vectors.shape[1],'known_item_hit_at_5_and_mrr':d.groupby('model')[['hit_at_5','reciprocal_rank']].mean().to_dict('index'),'note':'Authored known-item queries; not exhaustive relevance judgments.'}
def flan():
    from rouge_score import rouge_scorer
    import torch
    lang=shared.get('lang')
    if lang is None:
        lang=NeuralLanguageEngine.__new__(NeuralLanguageEngine);lang.device='cuda' if torch.cuda.is_available() else 'cpu';lang.tokenizer=lang.generator=None
    shared['generator']=lang
    scorer=rouge_scorer.RougeScorer(['rouge1','rougeL'],use_stemmer=True); rows=[]
    for aid,ref in SUMMARIES.items():
        text=raw.set_index('article_id').at[aid,'content']; result=lang.summarize_experimental(text); pred=result['summary']; assert pred.strip() and result['method'].startswith('FLAN-T5')
        scores=scorer.score(ref,pred);rows.append(dict(article_id=aid,reference=ref,summary=pred,chunks=result['chunks'],rouge1=scores['rouge1'].fmeasure,rougeL=scores['rougeL'].fmeasure,compression_ratio=len(pred.split())/len(text.split()),factual_review='PENDING HUMAN REVIEW'))
    d=pd.DataFrame(rows);d.to_csv(OUT/'summaries.csv',index=False)
    expansion=lang.expand_query('renewable energy storage'); assert expansion.strip(); (OUT/'query_expansion.txt').write_text(expansion)
    return {'mean_rouge1':d.rouge1.mean(),'mean_rougeL':d.rougeL.mean(),'mean_compression_ratio':d.compression_ratio.mean(),'cases':len(d),'factual_consistency':'Not automatically established; review summaries against originals.'}
def marian():
    import sacrebleu
    mt=NeuralMultilingualProcessor();shared['mt']=mt;rows=[]
    for src,text,ref in MT:
        detected=mt.detect_language(text);pred=mt.translate(text,src);assert pred.strip();rows.append(dict(language=src,detected=detected,input=text,reference=ref,translation=pred,detection_correct=detected==src))
    d=pd.DataFrame(rows);d.to_csv(OUT/'translation.csv',index=False); scores={}
    for lang,g in d.groupby('language'):
        hyp=g.translation.tolist();ref=[g.reference.tolist()];scores[lang]={'BLEU':sacrebleu.corpus_bleu(hyp,ref).score,'chrF':sacrebleu.corpus_chrf(hyp,ref).score,'detection_accuracy':g.detection_correct.mean()}
    return {'scores':scores,'cases':len(d),'note':'Small authored reference fixtures; not a representative multilingual corpus.'}
def ner():
    import spacy
    nlp=spacy.load('en_core_web_sm');shared['nlp']=nlp;rows=[];tp=fp=fn=0;etp=efp=efn=0
    allowed={'PERSON','ORG','GPE','LOC'}
    def edges(doc):
        return {tuple(sorted(p)) for sent in doc.sents for p in combinations(sorted({e.text for e in sent.ents if e.label_ in allowed}),2)}
    for text,gold in NER:
        doc=nlp(text);pred={(e.text,e.label_) for e in doc.ents};gold=set(gold);tp+=len(pred&gold);fp+=len(pred-gold);fn+=len(gold-pred)
        ge=set() if 'London hosted' in text else set(combinations(sorted({t for t,l in gold if l in allowed}),2)); pe=edges(doc);etp+=len(pe&ge);efp+=len(pe-ge);efn+=len(ge-pe)
        rows.append(dict(text=text,gold=repr(gold),predicted=repr(pred),expected_edges=repr(ge),predicted_edges=repr(pe)))
    pd.DataFrame(rows).to_csv(OUT/'ner_fixtures.csv',index=False)
    frame=shared['frame']; counts=Counter(); records=Counter(); mentions=[]
    for row,doc in zip(frame.itertuples(),nlp.pipe(frame.full_text,batch_size=64)):
        for e in doc.ents: mentions.append(dict(article_id=row.article_id,source=row.source,text=e.text,label=e.label_,start=e.start_char,end=e.end_char))
        counts.update(edges(doc));records[row.source]+=1
    pd.DataFrame(mentions).to_csv(OUT/'ner_mentions.csv',index=False);pd.DataFrame([dict(entity_a=a,entity_b=b,articles=n) for (a,b),n in counts.most_common()]).to_csv(OUT/'ner_edges.csv',index=False)
    def score(t,p,n): return {'precision':t/max(1,t+p),'recall':t/max(1,t+n),'f1':2*t/max(1,2*t+p+n)}
    return {'records_processed':sum(records.values()),'mentions':len(mentions),'unique_edges':len(counts),'fixture_ner':score(tp,fp,fn),'fixture_cooccurrence':score(etp,efp,efn),'note':'Exact surface/type fixture metrics only. Co-occurrence is not a factual relationship.'}
def integration():
    if not all(any(c['stage']==stage and c['status']=='EXECUTED' for c in checks) for stage in ('minilm','flan_t5','marianmt','spacy_ner')) or not all(k in shared for k in ('lang','generator','mt','nlp')): raise OSError('Prerequisite neural stages did not all execute')
    frame=shared['frame'];topics=TopicDiscoveryEngine(n_topics=8).fit(frame.full_text_processed.tolist())
    for m,x in topics.distributions.items(): frame[m+'_topic']=np.where(x.sum(axis=1)>0,x.argmax(axis=1),-1)
    lang=shared['lang'];lang.frame=frame; base=ArticleAnalyzer(frame,'Expanded real corpus');assert base.nlp is not None
    bot=NewsBot2(base,topics,lang,shared['mt'],ConversationalInterface(lang,topics));tests=[]
    def test(name,fn):
        try: assert fn();tests.append((name,'PASS',''))
        except Exception as e:tests.append((name,'FAIL',str(e)))
    test('English article',lambda:bool(bot.analyze('','The city opened a new library in London.','en')['summary']['summary']))
    test('Spanish to analysis',lambda:bot.analyze('',MT[0][1],'es')['language']=='es')
    test('French to analysis',lambda:bot.analyze('',MT[6][1],'fr')['language']=='fr')
    test('Search returns matches',lambda:bool(bot.query('Find technology articles about computer viruses')['results']))
    test('Follow-up summary',lambda:bot.query('Summarize the first one')['intent']=='summarize')
    test('Historical trend',lambda:bot.query('Show technology trends')['intent']=='trends')
    test('Reset context',lambda:bot.query('reset')['intent']=='reset' and not bot.conversation.state)
    pd.DataFrame(tests,columns=['test','status','detail']).to_csv(OUT/'neural_integration.csv',index=False)
    if any(t[1]=='FAIL' for t in tests):raise AssertionError('Integration check failure; see neural_integration.csv')
    return {'passed':len(tests),'total':len(tests)}
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--preflight',action='store_true');args=parser.parse_args()
    raw=pd.read_csv(DATA);run('preflight',preflight)
    if not args.preflight:
        if checks[0]['status']!='EXECUTED':sys.exit(1)
        shared['frame']=prepare(raw)
        for name,fn in [('minilm',retrieval),('flan_t5',flan),('marianmt',marian),('spacy_ner',ner),('integration',integration)]:run(name,fn)
