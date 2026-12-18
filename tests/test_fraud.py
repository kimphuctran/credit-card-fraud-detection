import unittest
import numpy as np
from fraud import FraudDetectors, evaluate, upper_limit, synthetic

class Tests(unittest.TestCase):
    def test_limit(self):
        self.assertEqual(upper_limit(np.arange(99),.05),94)
        with self.assertRaises(ValueError):upper_limit(np.arange(4),.01)
    def test_fit_and_scores(self):
        X,C,T,y=synthetic(42)
        model=FraudDetectors(max_ocsvm=400).fit(X[:500],C[:500])
        batch=model.score(T[:30]);single=model.score(T[0])
        for k in batch:
            self.assertAlmostEqual(batch[k][0],single[k][0],places=9)
            np.testing.assert_array_equal(model.predict(T[:30])[k],batch[k]>model.thresholds[k])
        self.assertGreater(model.gamma,0)
    def test_metrics(self):
        r=evaluate(np.array([False,False,True,True]),np.array([0.,2.,3.,1.]),1.5)
        self.assertEqual((r["tp"],r["tn"],r["fp"],r["fn"]),(1,1,1,1))
        self.assertEqual(r["f1"],.5)
if __name__=="__main__":unittest.main()
