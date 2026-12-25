import unittest
from model.predict import inference, load_model
from model.preprocess import clean
from streamlit.testing.v1 import AppTest

class TestProject(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(clean('Reuters - <b>NEW</b> markets https://t.com/a'), 'new markets')

    def test_invalid(self):
        for x in ['', '1234', 'خبر بالعربي', 'a'*12001]:
            with self.assertRaises(ValueError):
                inference(x)

    def test_explanation(self):
        text='The software company announced record profits and quarterly sales.'
        r=inference(text)
        self.assertAlmostEqual(r['gap'],sum(v for w,v in r['terms'])+r['intercept'])
        self.assertEqual(r['topic'],load_model().predict([clean(text)])[0])
        self.assertEqual(set(dict(r['terms'])),set(clean(text).split()))

    def test_ui(self):
        a=AppTest.from_file('app.py',default_timeout=30).run()
        for i,desk in enumerate(['Sci/Tech','Business','Sports','World','Business']):
            a.button[i].click().run()
            self.assertFalse(a.exception)
            self.assertTrue(any(f'<strong>{desk}</strong>' in m.value for m in a.markdown))
        a.button[5].click().run()
        self.assertTrue(a.info)
