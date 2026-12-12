"""Limited, auditable fallback; not a statistical NER model or relation extractor."""
import re
from itertools import combinations
from collections import Counter
ALIASES={
 'Barack Obama':('PERSON','Barack Obama'),'Donald Trump':('PERSON','Donald Trump'),'Hillary Clinton':('PERSON','Hillary Clinton'),'George W. Bush':('PERSON','George W. Bush'),'Tony Blair':('PERSON','Tony Blair'),'Gordon Brown':('PERSON','Gordon Brown'),'Steve Jobs':('PERSON','Steve Jobs'),'Bill Gates':('PERSON','Bill Gates'),
 'Microsoft':('ORG','Microsoft'),'Apple Inc.':('ORG','Apple Inc.'),'Apple Inc':('ORG','Apple Inc.'),'Google':('ORG','Google'),'Facebook':('ORG','Facebook'),'United Nations':('ORG','United Nations'),'European Union':('ORG','European Union'),'BBC':('ORG','BBC'),'Federal Reserve':('ORG','Federal Reserve'),'Manchester United':('ORG','Manchester United'),'Goldman Sachs':('ORG','Goldman Sachs'),'Trump Tower':('FAC','Trump Tower'),
 'New York City':('GPE','New York City'),'New York':('GPE','New York'),'London':('GPE','London'),'Paris':('GPE','Paris'),'Washington DC':('GPE','Washington DC'),'Washington, D.C.':('GPE','Washington DC'),'Seattle':('GPE','Seattle'),'United States':('GPE','United States'),'United Kingdom':('GPE','United Kingdom'),'California':('GPE','California'),'Texas':('GPE','Texas'),'France':('GPE','France'),'Germany':('GPE','Germany'),'China':('GPE','China'),'Japan':('GPE','Japan'),'Canada':('GPE','Canada')}
PAT=re.compile(r'(?<!\w)(?:'+'|'.join(re.escape(x) for x in sorted(ALIASES,key=len,reverse=True))+r')(?!\w)')
def known_entities(text):
 return [{'text':m.group(),'label':ALIASES[m.group()][0],'canonical':ALIASES[m.group()][1]} for m in PAT.finditer(text)]
def known_relations(text):
 edges=set()
 for sentence in re.split(r'(?<=[.!?])\s+',text):
  names=sorted({e['canonical'] for e in known_entities(sentence) if e['label'] in {'PERSON','ORG','GPE','LOC'}})
  edges.update(combinations(names,2))
 return [{'entity_a':a,'entity_b':b,'type':'sentence co-occurrence (not factual relation)'} for a,b in sorted(edges)]
