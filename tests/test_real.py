"""Real corpus integration and restricted known-name/co-occurrence checks."""
from pathlib import Path
import json,time,pandas as pd
from collections import Counter
from src.engine import build,session_engine,recommend
from src.analysis.ner_extractor import known_entities,known_relations
P=Path(__file__).resolve().parents[1]; O=P/'results'/'local_rerun'; O.mkdir(parents=True,exist_ok=True)
start=time.perf_counter(); raw=pd.read_csv(P/'NewsBot_Web_App/data/newsbot_dataset.csv'); parts=build(raw,'Expanded HuffPost + BBC',neural=False); f,base,topics,lang,mt=parts; bot=session_engine(parts)
checks=[]
def check(name,fn):
 try: assert fn(); checks.append({'check':name,'status':'PASS'})
 except Exception as e: checks.append({'check':name,'status':'FAIL','detail':str(e)})
check('7440 records indexed',lambda:len(f)==7440)
check('BBC dates remain unknown',lambda:f.loc[f.source.eq('BBC'),'date'].isna().all())
check('all topics finite and present',lambda:all(x.shape==(7440,8) for x in topics.distributions.values()))
check('both sources searchable',lambda:set(lang.frame.source)=={'BBC','HuffPost'})
check('nonsense query returns no hits',lambda:lang.search('zzzxxyyqqq').empty)
check('technology query filters',lambda:all(r['category']=='Technology' for r in bot.query('Show me technology news')['results']))
check('summarize followup with string ID',lambda:bot.query('Summarize the first one')['intent']=='summarize')
check('session isolation',lambda:not session_engine(parts).conversation.state)
check('date filter excludes unknown BBC dates',lambda:all(r['source']=='HuffPost' for r in bot.query('Show me technology news this week')['results']))
check('recommendation filters',lambda:len(recommend(f,['Finance'],['positive'],''))>0 and recommend(f,['Finance'],['positive'],'').category.eq('Finance').all())
check('article analysis returns summary and margins',lambda:bool(bot.analyze('New AI chips','Engineers designed a new processor for cloud computing.','en')['summary']['summary']) and 'not probabilities' in bot.analyze('New AI chips','Engineers designed a new processor for cloud computing.','en')['score_type'])
check('translation fixture explicitly offline',lambda:mt.translate('Los investigadores desarrollaron un nuevo sistema de inteligencia artificial.','es').startswith('Researchers'))
check('Trump Tower not person',lambda:known_entities('Trump Tower in New York')[0]['label']=='FAC')
check('co-occurrence fixture expected edge',lambda:any(x['entity_a']=='London' and x['entity_b']=='Microsoft' for x in known_relations('Microsoft opened an office in London.')))
check('no cross sentence edge',lambda:not known_relations('Microsoft opened an office. London is a city.'))
mentions=[]; edges=Counter()
for row in f.itertuples():
 for ent in known_entities(row.full_text): mentions.append({'article_id':row.article_id,'source':row.source,**ent})
 for edge in known_relations(row.full_text): edges[(edge['entity_a'],edge['entity_b'])]+=1
pd.DataFrame(mentions).to_csv(O/'limited_entity_mentions.csv',index=False); pd.DataFrame([{'entity_a':a,'entity_b':b,'records':n} for (a,b),n in edges.most_common()]).to_csv(O/'limited_entity_cooccurrences.csv',index=False)
check('real corpus co-occurrences produced',lambda:len(edges)>0 and all(a!=b for a,b in edges))
pd.DataFrame(checks).to_csv(O/'real_engine_tests.csv',index=False)
summary={'checks':len(checks),'passed':sum(c['status']=='PASS' for c in checks),'known_name_mentions':len(mentions),'unique_cooccurrence_edges':len(edges),'records_with_known_mentions':len({m['article_id'] for m in mentions}),'wall_seconds':time.perf_counter()-start,'ner_limit':'curated known-name matcher only; not general NER accuracy or factual relationship extraction'}
(O/'engine_metrics.json').write_text(json.dumps(summary,indent=2)); print(pd.DataFrame(checks).to_string(index=False)); print(summary)

if summary["passed"] != summary["checks"]: raise SystemExit(1)
