import unittest
from src.language_models.summarizer import lead_summary
from src.engine import LanguageEngine, NeuralLanguageEngine
class SummaryTests(unittest.TestCase):
    def test_lead_retains_main_event(self):
        text='The city opened a library. Residents attended. A third fact. A fourth detail.'
        self.assertEqual(lead_summary(text)['summary'],'The city opened a library. Residents attended. A third fact.')
    def test_decimal_and_negation(self):
        self.assertEqual(lead_summary('Growth reached 3.7%. Rates did not rise.')['summary'],'Growth reached 3.7%. Rates did not rise.')
    def test_short_input(self): self.assertEqual(lead_summary('Short headline')['summary'],'Short headline')
    def test_empty(self):
        with self.assertRaises(ValueError): lead_summary('   ')
    def test_word_target(self):
        self.assertEqual(lead_summary('First sentence. '+('word '*110)+'end.')['summary'],'First sentence.')
    def test_long_first_sentence_not_truncated(self):
        text=('word '*120)+'end.';self.assertEqual(lead_summary(text)['summary'],text)
    def test_neural_default_without_weights(self):
        # Test default route only; not a neural inference test.
        engine=NeuralLanguageEngine.__new__(NeuralLanguageEngine)
        self.assertEqual(engine.summarize('An event occurred.')['method'],'Extractive lead (source wording)')
    def test_local_default(self):
        self.assertEqual(LanguageEngine().summarize('An event occurred.')['summary'],'An event occurred.')
if __name__=='__main__': unittest.main()
