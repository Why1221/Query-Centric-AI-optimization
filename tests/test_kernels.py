"""Offline checks of estimator, selection, cache and full-text coverage semantics."""
import importlib.util
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'TPC-DS'),str(ROOT/'TPC-DS/revision'),str(ROOT/'LLM/src')]
import experiments as helper
import core as tpc
import shared
from auto_adaptive_layer import apply_policy


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


llm=load('llm_test_core',ROOT/'LLM/revision/core.py')
embedding=load('embedding_test_core',ROOT/'LLM/revision/encoders.py')


class KernelTests(unittest.TestCase):
    def test_undefined_average(self):
        self.assertTrue(np.isnan(tpc.aggregate(np.zeros(5),np.ones(5),'AVG')))
        self.assertTrue(np.isnan(tpc.relative_error(float('nan'),10)))

    def test_aqp_draw_multiplicity_and_cache(self):
        labels=np.ones(1000,int);values=np.full(1000,3.)
        trace=tpc.aqp_trial(labels,values,'SUM',42,tpc)
        self.assertEqual(trace[-1]['estimated_agg'],3000.)
        self.assertLessEqual(trace[-1]['total_oracle_rows'],trace[-1]['cumulative_draws'])
        self.assertEqual(trace[-1]['cumulative_draws'],250)

    def test_plateau_rule(self):
        self.assertEqual(tpc.plateau_index([np.nan]+[20.]*24),6)
        self.assertIsNone(tpc.plateau_index([np.nan]+[5.]*24))

    def test_fixed_draw_budget(self):
        labels=np.arange(1000)%2;values=np.ones(1000)
        rows=[tpc.fixed_draw_trial(labels,values,'SUM',42,tpc,p) for p in [.5,1.,2.]]
        self.assertEqual(len({r['draw_stream_sha256'] for r in rows}),1)
        self.assertEqual(len({r['total_oracle_rows'] for r in rows}),1)

    def test_shared_execution(self):
        rng=np.random.default_rng(7);x=rng.normal(size=(1000,3));y=(x[:,0]>0).astype(int)
        rows=shared.replay(7,x,y,np.ones(1000),'SUM',
            dict(threshold=.9,audit_sample_pct=10,min_samples_leaf=10),helper,tpc,2)
        self.assertTrue(all(r['completion_order_parity'] and r['aqp_original_parity'] for r in rows))
        self.assertTrue(all(r['union_rows']<=r['pm_rows']+r['aqp_rows'] for r in rows))

    def test_cache_does_not_expose_unqueried_labels(self):
        cache=shared.SampleOracle(np.array([0,1,1]))
        with self.assertRaises(ValueError):cache.read(np.array([1]))
        np.testing.assert_array_equal(cache.request(np.array([1,1,2])),[1,1,1])
        self.assertEqual(cache.calls,2)

    def test_pm_policy_identity(self):
        pred=np.array([[1.,1.,1.],[0.,2.,3.],[0.,.2,.4]])
        scores=np.array([[1.,4.,3.],[0.,5.,5.],[3.,1.,2.]],dtype=np.float32)
        quality=(scores>=3).astype(np.float32)
        picks,calls,branches,_=llm.pm_select(pred,scores,.1,2.5,True,0)
        groups={i:np.arange(i*3,(i+1)*3) for i in range(3)}
        q,c=apply_policy(pred.ravel(),scores.ravel(),quality.ravel(),groups,.1,2.5,True,0)
        self.assertEqual(q,float(quality[np.arange(3),picks].mean()))
        self.assertEqual(c,float(calls.mean()))
        self.assertEqual(list(branches),['skip','filter','fallback'])

    def test_ties_and_matched_calls(self):
        scores=np.array([[1.,2.,2.],[3.,2.,1.]],dtype=np.float32)
        picks=np.array([2,0]);quality=np.ones_like(scores)
        v=llm.metric_vectors(scores,quality,picks,np.ones(2))
        self.assertEqual(v['top1_id_agreement'].mean(),.5)
        self.assertEqual(v['top1_score_agreement'].mean(),1.)
        _,calls=llm.uniform_budget(scores,3,42)
        self.assertEqual(calls.sum(),3)

    def test_fulltext_chunks_cover_all_tokens(self):
        tokens=[[101,20,*range(50),102]]
        chunks,owners,weights=embedding.fulltext_chunks(tokens,[20],limit=12)
        self.assertEqual([v for c in chunks for v in c[2:-1]],list(range(50)))
        self.assertEqual(weights.sum(),50)
        self.assertTrue(all(len(c)<=12 for c in chunks))


if __name__=='__main__':
    unittest.main()
