import unittest
import numpy as np
from benchmark_ulb import split_indices, build_view

class BenchmarkTests(unittest.TestCase):
    def test_partitions_and_duplicate_groups(self):
        y=np.r_[np.zeros(1250,dtype=bool),np.ones(250,dtype=bool)]
        # Fraud labels distributed across time. Duplicate keys exercise group split.
        rng=np.random.default_rng(42);order=rng.permutation(len(y));y=y[order]
        times=np.arange(len(y))//2;keys=np.arange(len(y))//2
        splits=split_indices(times,y,keys,2026)
        for p in splits.values():
            self.assertFalse(y[p["fit"]].any())
            self.assertFalse(y[p["cal"]].any())
            self.assertEqual(len(np.unique(np.r_[p["fit"],p["cal"],p["test"]])),sum(len(p[k]) for k in ("fit","cal","test")))
        p=splits["randomized"]
        self.assertEqual(len(p["balanced"]),400)
        self.assertEqual(int(y[p["test"][p["balanced"]]].sum()),200)
        self.assertEqual(len(np.intersect1d(keys[p["fit"]], keys[p["test"]])),0)
        self.assertEqual(len(np.intersect1d(keys[p["cal"]], keys[p["test"]])),0)
        c=splits["chronological"]
        self.assertLess(times[c["fit"]].max(),times[c["cal"]].min())
        self.assertLess(times[c["cal"]].max(),times[c["test"]].min())
    def test_metrics_arent_selected_by_test_labels(self):
        cal={"OCSVM":np.arange(100,dtype=float)}
        s={"OCSVM":np.array([0.,99.,100.,1.])}
        v1=build_view(np.array([False,False,True,True]),s,cal,[.05])
        v2=build_view(np.array([True,True,False,False]),s,cal,[.05])
        self.assertEqual(v1["metrics"]["0.05"]["OCSVM"]["threshold"],v2["metrics"]["0.05"]["OCSVM"]["threshold"])
if __name__=="__main__":unittest.main()
