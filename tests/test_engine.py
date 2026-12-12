import unittest
from src.engine import build, fixture_data, session_engine, recommend, prepare

class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.parts=build(fixture_data())
    def setUp(self): self.bot=session_engine(self.parts)
    def test_corpus(self): self.assertEqual(len(self.parts[0]),48)
    def test_article(self):
        r=self.bot.analyze('New AI chips','Engineers developed a new artificial intelligence processor for cloud computing.','en')
        self.assertEqual(r['category'],'Technology'); self.assertTrue(r['summary']['summary']); self.assertEqual(len(r['topics']['lda']),6)
    def test_conversation(self):
        r=self.bot.query('Show me positive technology news'); self.assertTrue(r['results']); self.assertTrue(all(x['category']=='Technology' for x in r['results'])); self.assertEqual(self.bot.query('Summarize the first one')['intent'],'summarize')
    def test_sessions(self):
        self.bot.query('Show me positive technology news'); other=session_engine(self.parts); self.assertFalse(other.conversation.state)
    def test_recommendation(self):
        result=recommend(self.parts[0],['Finance'],['positive'],''); self.assertTrue(len(result)); self.assertTrue(result.category.eq('Finance').all()); self.assertTrue(result.full_label.eq('positive').all())
    def test_empty(self):
        with self.assertRaises(ValueError): self.bot.analyze('','','en')
    def test_translation_fixture(self):
        r=self.bot.analyze('','Los investigadores desarrollaron un nuevo sistema de inteligencia artificial.','es'); self.assertEqual(r['language'],'es'); self.assertIn('Researchers',r['full_text'])
    def test_unseen_translation(self):
        with self.assertRaises(ValueError): self.bot.analyze('','Un texto no incluido.','es')
    def test_bad_dataset(self):
        with self.assertRaises(ValueError): prepare(fixture_data().drop(columns='title'))
    def test_unknown_search(self): self.assertTrue(self.parts[3].search('zzzxxyy').empty)

if __name__=='__main__': unittest.main()
