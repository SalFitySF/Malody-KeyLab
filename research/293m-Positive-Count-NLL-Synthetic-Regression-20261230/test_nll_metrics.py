"""Pure in-memory synthetic regression tests. No dataset, model, or file I/O."""
import copy
import json
import math
import unittest
import numpy as np
import nll_metrics as m


def zinb(y, mu=1.0, r=1.0, pi=.2):
    return np.broadcast_to([mu,r,pi], (len(y),3)).copy()


def edition(group, y, fast=None, weak=None, improved=False):
    y=np.asarray(y,np.int64); n=np.zeros(len(y),np.int64)
    f=np.zeros(len(y),bool) if fast is None else np.asarray(fast,bool)
    wk=np.zeros(len(y),bool) if weak is None else np.asarray(weak,bool)
    full=zinb(y); local=zinb(y,2.); simple=zinb(y,3.); shuffle=zinb(y,2.5)
    if improved:
        pi=np.where(y==0,.95,.01)
        full=np.column_stack((np.where(y==0,.01,y/(1-pi)),np.full(len(y),6.),pi))
        local=np.column_stack(((y+6)*2,np.ones(len(y)),np.full(len(y),.1)))
        simple=local.copy();shuffle=local.copy()
    preds=dict(Full=full,Local=local,Simple=simple,ShuffleFit=shuffle)
    return m.score_edition(group,y,n,np.arange(len(y)),f,wk,preds,n,n+.25,
        {s:(local,np.ones(len(y),bool))for s in m.SWAPS})


class PositiveNLL(unittest.TestCase):
    def test_closed_form_zero_and_positive_counts(self):
        # With r=1, NB is geometric; mu=2 gives q=1/3.
        y=np.array([0,1,3,12])
        v=zinb(y,mu=2,r=1,pi=.25)
        p=np.array([.25+.75/3]+[.75/3*(2/3)**int(k) for k in y[1:]])
        np.testing.assert_allclose(m.log_probability(v,y),np.log(p),rtol=0,atol=2e-14)
        np.testing.assert_allclose(m.negative_log_likelihood(v,y),-np.log(p),rtol=0,atol=2e-14)
        self.assertTrue(np.all(m.negative_log_likelihood(v,y)>0))

    def test_total_mass_and_zero_inflation(self):
        y=np.arange(2000);p=np.exp(m.log_probability(zinb(y,3,1,.3),y))
        self.assertAlmostEqual(float(p.sum()),1.,places=12)
        self.assertAlmostEqual(float(p[0]),.3+.7/4.,places=12)
        self.assertAlmostEqual(float(np.sum(y*p)),.7*3.,places=12)

    def test_high_counts_even_beyond_zero_capacity(self):
        y=np.array([0,1,80,200,10000])
        v=zinb(y,10,1.1,.02);n=np.zeros(len(y),int)
        stats=m.metrics(y,n,np.arange(len(y)),y>10,y<2,v)
        loss=m.negative_log_likelihood(v,y)
        self.assertTrue(np.isfinite(loss).all())
        self.assertTrue((loss>=0).all())
        self.assertEqual(stats['gap']['n'],4)
        self.assertEqual(stats['gap']['native'],10281)
        self.assertAlmostEqual(stats['gap']['nll_sum'],float(loss[1:].sum()))
        self.assertGreater(loss[-1],loss[-2])
        self.assertEqual(stats['8beat']['n'],2)
        self.assertNotIn('nll_sum',stats['8beat'])

    def test_legacy_sign_would_reverse_good_and_bad(self):
        # This explicitly reproduces the sign bug without reading legacy files.
        y=np.array([0]*8)
        good=m.negative_log_likelihood(zinb(y,mu=.02,r=1,pi=.75),y).mean()
        bad=m.negative_log_likelihood(zinb(y,mu=6,r=1,pi=.05),y).mean()
        self.assertLess(good,bad)
        self.assertTrue(m.relative_gain(good,bad,.05))
        self.assertFalse(m.relative_gain(bad,good,.05))
        legacy_lower_is_better=lambda a,b:a<=(1-.05)*b+1e-9
        self.assertTrue(legacy_lower_is_better(-bad,-good))
        self.assertFalse(legacy_lower_is_better(-good,-bad))

    def test_zero_and_relative_threshold_boundaries(self):
        self.assertTrue(m.relative_gain(95.,100.,.05))
        self.assertFalse(m.relative_gain(95.1,100.,.05))
        self.assertTrue(m.relative_gain(98.,100.,.02))
        self.assertFalse(m.relative_gain(98.1,100.,.02))
        self.assertTrue(m.relative_gain(0.,1.,.05))
        self.assertFalse(m.relative_gain(0.,0.,.05))
        self.assertFalse(m.relative_gain(1e-15,1e-15,.05))
        self.assertFalse(m.relative_gain(.99e-15,1e-15,.05))
        self.assertTrue(m.noninferior(0.,0.))
        self.assertFalse(m.noninferior(-.1,0.))
        self.assertFalse(m.relative_gain(None,1.,.05))
        self.assertFalse(m.relative_gain(float('nan'),1.,.05))
        self.assertFalse(m.relative_gain(0.,float('inf'),.05))

    def test_invalid_probability_and_count_rejected(self):
        for v,y in [(np.array([[0.,1.,.1]]),[0]), (np.array([[1.,.49,.1]]),[0]),
                    (np.array([[1.,1.,0.]]),[0]),(np.array([[1.,1.,1.]]),[0]),
                    (np.array([[np.nan,1.,.1]]),[0]),(np.ones((1,2)),[0]),
                    (zinb([0]),[-1]),(zinb([0]),[1.5]),(zinb([0]),[np.inf])]:
            with self.subTest(shape=v.shape):
                with self.assertRaises(ValueError):m.negative_log_likelihood(v,y)

    def test_mother_macro_not_micro_or_unweighted_edition_mean(self):
        rows=[edition("opaque_a",[0],weak=[True]),
              edition("opaque_a",[3]*9),edition("opaque_b",[1]*2)]
        s=m.aggregate(rows);z=s["arms"]["Full"]["all"]
        # Independent closed-form geometric PMF with structural-zero pi=.2.
        x0=-math.log(.6);x1=-math.log(.2);x3=-math.log(.05)
        expected=((x0+x3)/2+x1)/2
        self.assertAlmostEqual(z["macro_nll"]["value"],expected,places=13)
        self.assertEqual(z["macro_nll"]["mothers"],2)
        self.assertEqual(z["n"],12)
        self.assertAlmostEqual(z["nll_sum"],x0+9*x3+2*x1,places=12)
        self.assertNotAlmostEqual(z["macro_nll"]["value"],z["nll_sum"]/z["n"],places=4)
        self.assertNotAlmostEqual(z["macro_nll"]["value"],(x0+x1+x3)/3,places=4)
        self.assertEqual(s["arms"]["Full"]["fast"]["macro_nll"],{"value":None,"mothers":0})
        self.assertEqual(s["arms"]["Full"]["fast"]["nll_sum"],0.)
        self.assertAlmostEqual(s["arms"]["Full"]["weak"]["macro_nll"]["value"],x0)
        self.assertEqual(s["arms"]["Full"]["weak"]["macro_nll"]["mothers"],1)
        self.assertNotIn("macro_nll",s["raw"]["hardC"]["all"])
        self.assertNotIn("macro_nll",s["arms"]["Full"]["8beat"])

    def test_schema_support_and_signed_input_guards(self):
        base=edition("opaque_a",[0,7])
        cases=[]
        old=copy.deepcopy(base);old.pop("nll_schema");cases.append(old)
        old=copy.deepcopy(base);old["arms"]["Full"]["all"]["nll_sum"]*= -1;cases.append(old)
        old=copy.deepcopy(base);old["arms"]["Full"]["fast"]["nll_sum"]=1e-20;cases.append(old)
        old=copy.deepcopy(base);old["arms"]["Full"]["all"]["n"]=1;cases.append(old)
        old=copy.deepcopy(base);old["raw"]["hardC"]["all"]["nll_sum"]=0.;cases.append(old)
        old=copy.deepcopy(base);old["exchange"][m.SWAPS[0]]["full_nll_sum"]=-1.;cases.append(old)
        old=copy.deepcopy(base);old["arms"]["Simple"]["rest"]["nll_sum"]=float('nan');cases.append(old)
        for row in cases:
            with self.assertRaises(ValueError):m.aggregate([row])

    def test_same_swap_sign_and_zero_changed(self):
        y=np.array([0,0,0,0]);good=zinb(y,.01,1,.9);bad=zinb(y,6,1,.05)
        all_=np.ones(len(y),bool);none=np.zeros(len(y),bool)
        a=m.swap_metrics(y,good,bad,all_);b=m.swap_metrics(y,bad,good,all_)
        self.assertGreater(a["swapped_nll_sum"]-a["full_nll_sum"],0.)
        self.assertLess(b["swapped_nll_sum"]-b["full_nll_sum"],0.)
        self.assertEqual(m.swap_metrics(y,good,bad,none),
                         dict(all=4,changed=0,full_nll_sum=0.,swapped_nll_sum=0.))
        row=edition("opaque_a",y)
        for s in m.SWAPS:row["exchange"][s]=m.swap_metrics(y,good,bad,none)
        agg=m.aggregate([row]);self.assertFalse(agg["exchange"][m.SWAPS[0]]["support"])
        self.assertEqual(agg["exchange"][m.SWAPS[0]]["macro_delta_nll"],dict(value=None,mothers=0))


class GatePanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        y=[0,2,6,15,0,0]
        # 24 purely fabricated mother identities; actual count distributions.
        cls.rows=[edition("synthetic_"+str(i),y,[False,True,True,True,False,False],
                           [False,True,False,False,False,False],True)for i in range(24)]
        cls.s=m.aggregate(cls.rows)
        cls.components=[m.aggregate(cls.rows[i:i+8])for i in [0,8,16]]
        cls.leave=m.aggregate(cls.rows[8:])

    def test_end_to_end_all_28_gates_positive_fixture(self):
        r=m.decision(self.s,self.components,self.leave)
        self.assertEqual(len(r["gates"]),28)
        self.assertTrue(r["passed"],[k for k,v in r["gates"].items() if not v])
        self.assertEqual(self.s["arms"]["Full"]["gap"]["n"],72)
        self.assertEqual(self.s["arms"]["Full"]["gap"]["macro_nll"]["mothers"],24)
        self.assertTrue(r["no_chart_or_promotion"])
        # JSON roundtrip preserves sign and exact gate decision.
        self.assertEqual(json.loads(json.dumps(r,allow_nan=False)),r)

    def test_bad_full_relative_and_stratum_directions(self):
        s=copy.deepcopy(self.s)
        for a in ("Simple","Local","ShuffleFit"):
            s["arms"][a]["all"]["macro_nll"]["value"]=1.
        s["arms"]["Full"]["all"]["macro_nll"]["value"]=2.
        for k in ("fast","weak","high","rest","gap"):
            s["arms"]["Full"][k]["macro_nll"]["value"]=2.
            s["arms"]["Local"][k]["macro_nll"]["value"]=1.
        gates=m.decision(s,self.components,self.leave)["gates"]
        self.assertTrue(all(not gates["full_NLL_vs_"+a+"_relative_gain"]
                            for a in ("Simple","Local","ShuffleFit")))
        self.assertTrue(all(not gates[k+"_NLL_keep_vs_Local"]
                            for k in ("fast","weak","high","rest","gap")))

    def test_component_and_leave_gates_and_missing(self):
        cc=copy.deepcopy(self.components);leave=copy.deepcopy(self.leave)
        for z in cc+[leave]:
            z["arms"]["Local"]["all"]["macro_nll"]["value"]=1.
        for z,value in zip(cc,[.95,.95,1.05]):
            z["arms"]["Full"]["all"]["macro_nll"]["value"]=value
        leave["arms"]["Full"]["all"]["macro_nll"]["value"]=.99
        key="components_two_of_three_and_each_loss_le5pct"
        g=m.decision(self.s,cc,leave)["gates"]
        self.assertTrue(g[key] and g["leave_largest_component_positive"])
        cc[-1]["arms"]["Full"]["all"]["macro_nll"]["value"]=1.051
        self.assertFalse(m.decision(self.s,cc,leave)["gates"][key])
        cc[-1]["arms"]["Full"]["all"]["macro_nll"]["value"]=None
        leave["arms"]["Full"]["all"]["macro_nll"]["value"]=1.
        g=m.decision(self.s,cc,leave)["gates"]
        self.assertFalse(g[key] or g["leave_largest_component_positive"])

    def test_zero_baseline_unsupported_stratum_and_context_controls(self):
        s=copy.deepcopy(self.s)
        s["arms"]["Local"]["all"]["macro_nll"]["value"]=0.
        s["arms"]["Full"]["all"]["macro_nll"]["value"]=0.
        s["arms"]["Full"]["weak"]["macro_nll"]=dict(value=None,mothers=0)
        s["exchange"][m.SWAPS[0]]["macro_delta_nll"]["value"]=-.01
        g=m.decision(s,self.components,self.leave)["gates"]
        self.assertFalse(g["full_NLL_vs_Local_relative_gain"])
        self.assertFalse(g["weak_NLL_keep_vs_Local"])
        self.assertFalse(g["three_matched_context_swaps_supported_and_harmful"])
        s["arms"]["Local"]["rest"]["macro_nll"]["value"]=-.5
        with self.assertRaises(ValueError):m.decision(s,self.components,self.leave)

    def test_raw_mae_control_does_not_use_nll(self):
        s=copy.deepcopy(self.s)
        # An excellent NLL alone cannot pass a worse raw mean forecast.
        s["raw"]["hardC"]["all"]["macro_mae"]["value"]=0.
        g=m.decision(s,self.components,self.leave)["gates"]
        self.assertFalse(g["full_MAE_all_vs_raw_hardC"])
        self.assertTrue(g["full_NLL_vs_Local_relative_gain"])


if __name__=="__main__":
    unittest.main(verbosity=2)
