import re

def recommend(frame,categories,sentiments,keywords,limit=10):
    result=frame.copy()
    if categories: result=result[result.category.isin(categories)]
    if sentiments: result=result[result.full_label.isin(sentiments)]
    words=[w.strip() for w in keywords.split(',') if w.strip()]
    if words:
        match=result.full_text.map(lambda t:sum(bool(re.search(re.escape(w),t,re.I)) for w in words))
        result=result.assign(preference_matches=match).query('preference_matches > 0').sort_values(['preference_matches','date'],ascending=False)
    else: result=result.sort_values('date',ascending=False)
    return result.head(limit)
