"""NewsBot 2.0: Streamlit presentation and optional personalization extension."""
import hashlib, io, json
from pathlib import Path
import pandas as pd
import streamlit as st
from engine import build, fixture_data, session_engine, recommend, CATEGORIES, parallel
from src.research.live_news import FEEDS, fetch_feeds, enrich, compare_terms, date_windows, frequent_terms

st.set_page_config(page_title='NewsBot Intelligence 2.0',page_icon='📰',layout='wide')
st.title('NewsBot Intelligence 2.0')
st.caption('ITAI 2373 · Natural Language Processing · Raymond Newton')
with st.sidebar:
    st.header('Corpus & models')
    upload=st.file_uploader('Prepared NewsBot CSV (HuffPost + BBC)' ,type=['csv'])
    local=Path(__file__).resolve().parent / 'data/newsbot_dataset.csv'
    neural=st.checkbox('Use pretrained MiniLM and MarianMT (optional FLAN-T5)',value=False,help='Requires optional dependencies, model downloads and sufficient memory.')
    st.caption('No API key required. The default uses local algorithms.')

@st.cache_resource(show_spinner='Building NLP index and topic models…')
def load_parts(raw,mode,neural):
    data=pd.read_csv(io.BytesIO(raw)) if raw is not None else fixture_data()
    return build(data,mode,neural)

raw=upload.getvalue() if upload else local.read_bytes() if local.exists() else None
mode='Uploaded CSV (user-supplied provenance)' if raw is not None else 'Synthetic demo (48 constructed records)'
if raw is None: st.warning('Synthetic demonstration mode: not real news or a real-data accuracy benchmark. Upload the original prepared CSV to switch.')
else: st.info('Analyzing the supplied CSV; source provenance is not independently verified by this app.')
try: parts=load_parts(raw,mode,neural)
except Exception as e:
    st.error(f'Could not initialize: {e}. Check the CSV and installed model dependencies.')
    if neural: st.info('Uncheck the pretrained-model option in the sidebar to return to the local engine.')
    st.stop()
frame,base,topics,language,mt=parts
key=(hashlib.sha256(raw).hexdigest() if raw is not None else 'fixture',neural)
if st.session_state.get('engine_key')!=key:
    st.session_state.engine=session_engine(parts)
    st.session_state.engine_key=key
    st.session_state.chat=[]
engine=st.session_state.engine
st.caption('Neural mode: MiniLM retrieval · MarianMT translation · extractive summaries by default' if neural else 'Local mode: TF-IDF / LSA retrieval · extractive summary · fixture-only translation')
st.caption('NER: '+('spaCy English model loaded' if base.nlp else 'limited known-name matcher — statistical model not installed'))
page=st.sidebar.radio('Navigate',['Dashboard','Article analysis','Batch analysis','Ask NewsBot','Preferences','Live news research'])

def table(data):
    cols=[c for c in ['article_id','title','content','category','source','date','full_label','similarity','preference_matches'] if c in data.columns]
    st.dataframe(data[cols],use_container_width=True,hide_index=True)

def render_result(r):
    a,b,c=st.columns(3)
    a.metric('Category',r['category']); b.metric('Sentiment',r['sentiment']['label']); c.metric('Language',r['language'])
    st.caption(r['base_mode']); st.write('**Summary**',r['summary']['summary']); st.caption(r['summary']['method']); st.caption(r['summary'].get('limitation',''))
    with st.expander('Source text used for analysis'): st.text(r['full_text'])
    if neural:
        st.warning('Experimental FLAN-T5 may omit or misstate facts. Compare its output with the source.')
        try:
            if st.session_state.get('experimental_summary_enabled', False):
                experimental=language.summarize_experimental(r['full_text']); st.write(experimental['summary']); st.caption(experimental['method'])
        except Exception as e: st.error(f'Experimental summary unavailable: {e}')
    if r['language']!='en': st.write('**Translated text**',r['full_text']); st.caption('MarianMT output; review required' if neural else 'Fixture reference lookup — not neural translation')
    st.bar_chart(pd.Series(r['category_scores'],name=r['score_type']))
    for method,weights in r['topics'].items():
        st.write(method.upper()+' topic weights')
        if weights is None: st.info('No known vocabulary for this text.')
        else: st.bar_chart(pd.Series(weights,index=[f'Topic {i}' for i in range(len(weights))]))
    st.write('**Entities and co-occurrences**'); st.caption(r['ner_status'])
    if r['entities']: st.dataframe(r['entities'],hide_index=True)
    if r['relationships']: st.dataframe(r['relationships'],hide_index=True)
    st.download_button('Export analysis JSON',json.dumps(r,default=str,indent=2),'article_analysis.json','application/json')

if page=='Dashboard':
    st.header('Corpus overview'); a,b,c=st.columns(3)
    a.metric('Records',len(frame)); b.metric('Categories',frame.category.nunique()); c.metric('Topics per model',topics.n_topics)
    st.caption(f'{frame.date.min().date()} through {frame.date.max().date()} · dated records only; {frame.date.isna().sum()} undated records')
    st.bar_chart(frame.source.value_counts())
    a,b=st.columns(2)
    with a: st.subheader('Category distribution'); st.bar_chart(frame.category.value_counts())
    with b: st.subheader('Sentiment distribution'); st.bar_chart(frame.full_label.value_counts())
    st.subheader('Topic discovery'); method=st.selectbox('Topic model',['lda','nmf'])
    st.dataframe(pd.DataFrame({'Topic':range(topics.n_topics),'Keywords':[', '.join(x) for x in topics.words(method)]}),hide_index=True)
    series=pd.DataFrame(topics.distributions[method],columns=[f'Topic {i}' for i in range(topics.n_topics)])
    series['month']=frame.date.dt.to_period('M').astype(str); st.line_chart(series[frame.date.notna()].groupby('month').mean())
    st.subheader('Sentiment over time'); st.line_chart(frame[frame.date.notna()].assign(month=frame.date.dt.to_period('M').astype(str)).pivot_table(index='month',columns='category',values='full_sentiment',aggfunc='mean'))
    st.download_button('Export corpus analysis',frame.to_csv(index=False),'newsbot_analysis.csv','text/csv')
elif page=='Article analysis':
    st.header('Analyze an article'); lang=st.selectbox('Input language',['en','es','fr','auto'],format_func=lambda x:{'en':'English','es':'Spanish','fr':'French','auto':'Detect automatically'}[x])
    with st.form('article'):
        title=st.text_input('Headline',value='New AI chips')
        content=st.text_area('Article text',value='The engineers developed a new artificial intelligence processor for cloud computing.',height=140)
        experimental=st.checkbox('Also generate experimental FLAN-T5 summary',value=False,disabled=not neural)
        go=st.form_submit_button('Analyze article')
    if not neural: st.caption('For offline Spanish/French demonstration, leave headline empty and paste one complete supported fixture below.')
    if not neural:
        with st.expander('Supported translation fixtures'):
            for code,t,e in parallel:
                if code!='en': st.code(t,language=None)
    if go:
        st.session_state.experimental_summary_enabled=experimental
        try: render_result(engine.analyze(title,content,None if lang=='auto' else lang))
        except Exception as e: st.error(str(e))
elif page=='Batch analysis':
    st.header('Batch analysis'); batch=st.file_uploader('CSV with title and content columns',type='csv',key='batch')
    st.caption('English input; first 25 rows to limit demo compute.')
    if batch and st.button('Analyze batch'):
        try:
            data=pd.read_csv(batch).fillna(''); assert {'title','content'}.issubset(data),'CSV needs title and content columns'
            output=[]
            for row in data.head(25).itertuples():
                try:
                    r=engine.analyze(row.title,row.content,'en'); output.append({'title':row.title,'category':r['category'],'sentiment':r['sentiment']['label'],'summary':r['summary']['summary'],'summary_method':r['summary']['method'],'entities':json.dumps(r['entities'])})
                except Exception as e: output.append({'title':row.title,'error':str(e)})
            df=pd.DataFrame(output); st.dataframe(df,hide_index=True); st.download_button('Download batch results',df.to_csv(index=False),'batch_results.csv','text/csv')
        except Exception as e: st.error(str(e))
elif page=='Ask NewsBot':
    st.header('Conversational news search'); st.caption('Try: Show me positive technology news → Summarize the first one → Show trends. Relative dates refer to the latest corpus date, not live news.')
    if st.button('Reset conversation'):
        engine.query('reset'); st.session_state.chat=[]
    if q:=st.chat_input('Ask about the corpus'):
        try: st.session_state.chat.append((q,engine.query(q)))
        except Exception as e: st.session_state.chat.append((q,{'message':str(e)}))
    for q,r in st.session_state.chat:
        with st.chat_message('user'): st.write(q)
        with st.chat_message('assistant'):
            st.write(r.get('message',''))
            if r.get('results'): table(pd.DataFrame(r['results']))
            if r.get('summary'):
                st.write(r['summary']); st.caption(f"{r.get('method','')} · {r.get('source','')} · {r.get('article_id','')}")
                if r.get('source_text'):
                    with st.expander('Source text'): st.text(r['source_text'])
            if r.get('topics'): st.bar_chart(pd.Series(r['topics']))
elif page=='Preferences':
    st.header('Personalized recommendations'); st.caption('Optional research extension: transparent category, sentiment and keyword preferences. Not a learned recommender.')
    cats=st.multiselect('Categories',CATEGORIES); sentiments=st.multiselect('Sentiment',['positive','negative','neutral']); words=st.text_input('Preferred entities or keywords (comma separated)')
    result=recommend(frame,cats,sentiments,words)
    if result.empty: st.info('No records match these preferences.')
    else: table(result); st.download_button('Export recommendations',result.to_csv(index=False),'recommendations.csv','text/csv')

else:
    st.header('Live news research · experimental extension')
    st.caption('On-demand RSS snapshots, not continuous streaming or forecasting. Source: [BBC News](https://www.bbc.com/news). Only feed headlines and descriptions are analyzed; open original links for context.')
    sections=st.multiselect('BBC News feeds',list(FEEDS),default=['World','Business','Technology'])
    @st.cache_data(ttl=600,show_spinner=False)
    def cached_feeds(selected): return fetch_feeds(selected)
    if st.button('Fetch current news',disabled=not sections):
        with st.spinner('Retrieving RSS feeds…'):
            snapshot,errors=cached_feeds(tuple(sections))
            st.session_state.live_snapshot=snapshot
            st.session_state.live_errors=errors
            st.session_state.pop('live_analysis_key',None)
    snapshot=st.session_state.get('live_snapshot')
    if snapshot is not None:
        for section,error in st.session_state.get('live_errors',{}).items(): st.warning(f'{section}: {error}')
        if snapshot.empty: st.info('No live feed records available. Try again later; no fabricated news is substituted.')
        else:
            st.metric('Unique fetched entries',len(snapshot))
            st.dataframe(snapshot[['title','section','date','url']],hide_index=True,column_config={'url':st.column_config.LinkColumn('Original BBC article')})
            if st.button('Analyze fetched stories'):
                with st.spinner('Analyzing feed headlines and descriptions…'):
                    st.session_state.live_analysis=enrich(snapshot,engine)
                    st.session_state.live_analysis_key=(tuple(snapshot.url),key)
            if st.session_state.get('live_analysis_key')==(tuple(snapshot.url),key):
                analyzed=st.session_state.live_analysis
                st.dataframe(analyzed.drop(columns=['content'],errors='ignore'),hide_index=True,column_config={'url':st.column_config.LinkColumn('Source')})
                if 'category' in analyzed: st.bar_chart(analyzed.category.value_counts())
                if 'sentiment' in analyzed: st.bar_chart(analyzed.sentiment.value_counts())
            st.subheader('Topics in this snapshot')
            st.bar_chart(frequent_terms(snapshot.title).set_index('term'))
            recent,older=date_windows(snapshot)
            st.subheader('Emerging headline terms')
            st.caption(f'Last 48 hours: {len(recent)} · preceding 2–7 days: {len(older)}. Document prevalence, not a forecast. Requires at least 5 dated items in each window.')
            trends=compare_terms(recent.title,older.title)
            if trends.empty: st.info('Insufficient dated coverage or repeated terms for a trend comparison.')
            else: st.dataframe(trends.head(15),hide_index=True); st.bar_chart(trends.head(10).set_index('term').difference_pp)
            st.subheader('Current versus historical headline coverage')
            if raw is None: st.info('Upload the real corpus for historical comparison; synthetic records are excluded.')
            else:
                st.caption('Compares current feed headlines with the uploaded archive headlines; source selection and period differences confound the comparison. Not a time-series forecast.')
                contrast=compare_terms(snapshot.title,frame.title)
                if not contrast.empty: st.dataframe(contrast.head(15),hide_index=True); st.bar_chart(contrast.head(10).set_index('term').difference_pp)
                else: st.info('Not enough records or repeated terms.')
                st.download_button('Export aggregate term comparison',contrast.to_csv(index=False),'live_archive_terms.csv','text/csv')
