import zipfile, pandas as pd, numpy as np, json, time
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, classification_report, silhouette_score
from sklearn.decomposition import LatentDirichletAllocation,NMF
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
from textblob import TextBlob
P=Path(__file__).resolve().parent; O=P/'results'/'local_rerun'; O.mkdir(parents=True,exist_ok=True); D=P/'NewsBot_Web_App'/'data'; D.mkdir(exist_ok=True)
M={'POLITICS':'Politics','BUSINESS':'Finance','MONEY':'Finance','ENTERTAINMENT':'Entertainment','SPORTS':'Sports','WELLNESS':'Wellness','TECH':'Technology'}
S={'POLITICS':333,'BUSINESS':167,'MONEY':167,'ENTERTAINMENT':333,'SPORTS':333,'WELLNESS':333,'TECH':334}
B={'politics':'Politics','business':'Finance','entertainment':'Entertainment','sport':'Sports','tech':'Technology'}
C=['article_id','title','content','category','original_category','date','source','word_count','link']; R={}
def save(): (O/'metrics.json').write_text(json.dumps(R,indent=2))
def prepare(root):
 with zipfile.ZipFile(root/'Huffingtonpostdataset.zip') as z: raw=pd.read_json(z.open('News_Category_Dataset_v3.json'),lines=True)
 h=raw[raw.category.isin(M)].copy(); h['original_category']=h.category; h['category']=h.category.map(M); h['title']=h.headline.fillna('').str.strip(); h['content']=h.short_description.fillna('').str.strip(); h['date']=pd.to_datetime(h.date,errors='coerce'); h['word_count']=(h.title+' '+h.content).str.split().str.len(); h['source']='HuffPost'; h['article_id']='HP-'+h.index.astype(str); before=len(h); h=h[(h.title!='')&(h.content!='')&h.date.notna()&(h.word_count>=15)].drop_duplicates(['title','content']).copy()
 a=pd.concat([h[h.original_category==c].sample(n=n,random_state=42) for c,n in S.items()],ignore_index=True).sample(frac=1,random_state=42).reset_index(drop=True)[C]; e=pd.concat([h[(h.original_category==c)&(~h.article_id.isin(a.article_id))].sample(n=n*2,random_state=42) for c,n in S.items()],ignore_index=True)[C]
 with zipfile.ZipFile(root/'learn-ai-bbc.zip') as z: b=pd.read_csv(z.open('BBC News Train.csv')); u=pd.read_csv(z.open('BBC News Test.csv'))
 br=len(b); b['content']=b.Text.fillna('').str.strip(); b['title']=b.content.str.split().str[:12].str.join(' '); b['category']=b.Category.map(B); b['original_category']=b.Category; b['source']='BBC'; b['date']=pd.NaT; b['link']=''; b['word_count']=b.content.str.split().str.len(); b['article_id']='BBC-'+b.ArticleId.astype(str); b=b[b.content.ne('')&b.category.notna()&(b.word_count>=15)].drop_duplicates('content')[C].copy(); f=pd.concat([a,e,b],ignore_index=True)
 assert len(a)==2000 and len(e)==4000 and f.article_id.is_unique and not f.duplicated(['title','content']).any(); assert f[['title','content','category']].notna().all().all()
 a.to_csv(D/'newsbot_original_2000.csv',index=False); f.to_csv(D/'newsbot_dataset.csv',index=False); f.groupby(['source','category']).size().unstack(fill_value=0).to_csv(O/'source_category_counts.csv')
 R['dataset']={'raw_huffpost':len(raw),'selected_before_cleaning':before,'eligible_huffpost':len(h),'original':len(a),'extra_huffpost':len(e),'bbc_labeled_raw':br,'bbc_eligible':len(b),'bbc_unlabeled_excluded':len(u),'combined':len(f),'missing_dates':int(f.date.isna().sum()),'duplicates':int(f.duplicated(['title','content']).sum()),'original_average_words':float(a.word_count.mean()),'original_min_words':int(a.word_count.min()),'categories':f.category.value_counts().to_dict(),'sources':f.source.value_counts().to_dict()}; save(); print(R['dataset'],flush=True)
 for x in [a,e,b,f]: x['full_text']=np.where(x.source.eq('BBC'),x.content,x.title+' '+x.content)
 return a,e,b,f

def classify(a,e,b):
 at,av=train_test_split(a,test_size=.2,stratify=a.category,random_state=42); bt,bv=train_test_split(b,test_size=.2,stratify=b.category,random_state=42); holdouts=pd.concat([av,bv]); rows=[]; cvrows=[]
 models={'NB':lambda:make_pipeline(TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True,min_df=1,max_features=50000),MultinomialNB(alpha=.1)),'LinearSVC':lambda:make_pipeline(TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True,min_df=2,max_features=50000),LinearSVC(C=1.5,random_state=42))}
 for name,tr in [('Original HuffPost',at),('Expanded HuffPost',pd.concat([at,e])),('Expanded + BBC',pd.concat([at,e,bt]))]:
  assert not set(tr.article_id)&set(holdouts.article_id); scores={k:cross_val_score(fn(),tr.full_text,tr.category,cv=StratifiedKFold(3,shuffle=True,random_state=42),scoring='f1_macro').mean() for k,fn in models.items()}; cvrows.extend({'training':name,'model':k,'cv_macro_f1':v} for k,v in scores.items()); best=max(scores,key=scores.get); model=models[best]().fit(tr.full_text,tr.category)
  for source,te in [('HuffPost',av),('BBC',bv)]:
   pred=model.predict(te.full_text); labels=sorted(te.category.unique()); rows.append(dict(training=name,model=best,cv_macro_f1=float(scores[best]),train_n=len(tr),test=source,test_n=len(te),accuracy=accuracy_score(te.category,pred),macro_f1=f1_score(te.category,pred,labels=labels,average='macro',zero_division=0))); pd.DataFrame(classification_report(te.category,pred,labels=labels,output_dict=True,zero_division=0)).T.to_csv(O/f'{name}_{source}_report.csv')
  print(name,scores,flush=True)
 pd.DataFrame(rows).to_csv(O/'classification_comparison.csv',index=False); pd.DataFrame(cvrows).to_csv(O/'classification_cv.csv',index=False); holdouts[['article_id','source','category']].to_csv(O/'holdout_ids.csv',index=False); R['classification']=rows; save(); print(pd.DataFrame(rows).to_string(index=False),flush=True)

def analysis(f):
 v=TfidfVectorizer(stop_words='english',ngram_range=(1,2),min_df=2,max_features=50000); X=v.fit_transform(f.full_text); rows=[]
 for cat,q in {'Politics':'government elections public policy','Finance':'banking investments financial markets','Sports':'football games athletes championships','Technology':'computers software digital devices','Entertainment':'movies music celebrities','Wellness':'fitness nutrition healthy living'}.items():
  s=(X@v.transform([q]).T).toarray().ravel(); idx=np.argsort(-s)[:5]; rows.extend({'query':q,'expected':cat,'rank':i+1,'article_id':f.iloc[j].article_id,'category':f.iloc[j].category,'source':f.iloc[j].source,'similarity':float(s[j])} for i,j in enumerate(idx))
 t=pd.DataFrame(rows); t.to_csv(O/'retrieval_results.csv',index=False); R['retrieval_category_precision_at_5_proxy']=float((t.category==t.expected).mean()); f['sentiment']=f.full_text.map(lambda s:float(TextBlob(s).sentiment.polarity)); f['sentiment_label']=np.where(f.sentiment>.05,'positive',np.where(f.sentiment<-.05,'negative','neutral')); f.groupby(['source','category','sentiment_label']).size().to_csv(O/'sentiment_counts.csv'); f[f.source.eq('HuffPost')].assign(month=f.date.dt.to_period('M').astype(str)).pivot_table(index='month',columns='category',values='sentiment',aggfunc='mean').to_csv(O/'sentiment_trends.csv'); save(); print('retrieval/sentiment done',flush=True)
 rows=[]
 for name,v,m in [('LDA',CountVectorizer(stop_words='english',min_df=4,max_features=5000),LatentDirichletAllocation(n_components=8,max_iter=4,learning_method='online',batch_size=256,random_state=42)),('NMF',TfidfVectorizer(stop_words='english',min_df=4,max_features=5000),NMF(n_components=8,max_iter=120,random_state=42,init='nndsvda'))]:
  X=v.fit_transform(f.full_text); w=normalize(m.fit_transform(X),norm='l1'); assert np.isfinite(w).all(); terms=v.get_feature_names_out(); rows.extend({'model':name,'topic':i,'keywords':', '.join(terms[np.argsort(a)[-10:][::-1]])} for i,a in enumerate(m.components_)); R[name]={'records':len(w),'topics':8,'vocab':len(terms)}
  if name=='LDA':
   lab=KMeans(n_clusters=8,n_init=5,random_state=42).fit_predict(w); R[name]['cluster_silhouette_sample']=float(silhouette_score(w,lab,sample_size=1000,random_state=42)); t=pd.DataFrame(w); t['month']=f.date.dt.to_period('M').astype(str).values; t[f.source.eq('HuffPost')].groupby('month').mean().to_csv(O/'topic_trends.csv')
  else: R[name]['reconstruction_error']=float(m.reconstruction_err_); R[name]['iterations']=int(m.n_iter_)
  pd.DataFrame(rows).to_csv(O/'topic_keywords.csv',index=False); save(); print(name,R[name],flush=True)
if __name__=='__main__':
 import sys
 start=time.perf_counter(); a,e,b,f=prepare(Path(sys.argv[1]) if len(sys.argv)>1 else P/'data'/'raw'); classify(a,e,b); analysis(f); R['wall_seconds']=time.perf_counter()-start; R['neural_validation']='Not executed: weights/packages absent and network DNS failed'; save()
