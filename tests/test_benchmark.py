import unittest
import numpy as np
import pandas as pd
from benchmark import FEATURES, TARGET, prepare, evaluate

class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(42)
        self.data=pd.DataFrame(rng.normal(size=(80,len(FEATURES))),columns=FEATURES)
        self.data[TARGET+' ']=rng.uniform(.2,.9,80)
        self.data['Serial No.']=range(80)
    def test_schema(self):
        X,y=prepare(self.data)
        self.assertNotIn('Serial No.',X)
        self.assertNotIn(TARGET,X)
        self.assertEqual(len(y),80)
    def test_execution(self):
        result=evaluate(self.data)
        self.assertEqual(result['train']+result['test'],80)
        self.assertTrue(0<=result['ridge']['mae']<=1)
    def test_invalid_target(self):
        self.data[TARGET+' ']=2
        with self.assertRaises(ValueError):
            prepare(self.data)
