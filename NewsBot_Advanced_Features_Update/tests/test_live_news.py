import unittest
from unittest.mock import patch, MagicMock
import pandas as pd
from src.research.live_news import parse_feed, fetch_feeds, compare_terms, date_windows, frequent_terms, enrich
from src.engine import build,fixture_data,session_engine
XML=b'''<rss><channel><item><title>AI chips &amp; processors</title><description>&lt;b&gt;Engineers develop chips.&lt;/b&gt;</description><link>https://www.bbc.com/news/example</link><pubDate>Sat, 12 Dec 2026 12:00:00 GMT</pubDate></item><item><title>Bad link</title><link>https://other.example/item</link></item><item><title>Undated news</title><link>https://www.bbc.co.uk/news/example2</link></item></channel></rss>'''
class ResearchTests(unittest.TestCase):
    def test_parse(self):
        rows=parse_feed(XML,'Technology'); self.assertEqual(len(rows),2); self.assertEqual(rows[0]['content'],'Engineers develop chips.'); self.assertIsNone(rows[1]['date'])
    def test_xml_reject(self):
        with self.assertRaises(ValueError): parse_feed(b'<!DOCTYPE rss><rss/>','World')
    def test_fetch_dedup(self):
        with patch('src.research.live_news.build_opener') as mock:
            mock.return_value.open.return_value.__enter__.return_value.read.return_value=XML
            frame,err=fetch_feeds(['World','Business']); self.assertEqual(len(frame),2); self.assertFalse(err)
    def test_fetch_failure(self):
        with patch('src.research.live_news.build_opener') as mock:
            mock.return_value.open.side_effect=OSError('network unavailable'); frame,err=fetch_feeds(['World']); self.assertTrue(frame.empty); self.assertIn('World',err)
    def test_unknown_feed(self):
        with self.assertRaises(ValueError): fetch_feeds(['invalid'])
    def test_comparison(self):
        result=compare_terms(['chip chip']*5,['bank']*5); self.assertEqual(result.iloc[0].difference_pp,100); self.assertEqual(result.iloc[0].recent_documents,5)
    def test_small_window(self): self.assertTrue(compare_terms(['chip']*4,['bank']*5).empty)
    def test_date_windows(self):
        frame=pd.DataFrame({'date':['2026-12-12','2026-12-09',None,'2026-12-14']}); a,b=date_windows(frame,'2026-12-13T00:00:00Z'); self.assertEqual(len(a),1); self.assertEqual(len(b),1)
    def test_frequency(self): self.assertEqual(frequent_terms(['chip chip','chip']).iloc[0].documents,2)
    def test_enrich(self):
        bot=session_engine(build(fixture_data())); out=enrich(pd.DataFrame(parse_feed(XML,'Technology')),bot); self.assertEqual(len(out),2); self.assertTrue(out.analysis_error.eq('').all()); self.assertIn('summary',out)
if __name__=='__main__': unittest.main()
