import math,unittest,random
from run import training_manifest
from calibration import *
class Tests(unittest.TestCase):
 def test_truncated_bernoulli(self):
  ms,ws=subset_choices([.5,.5],1)
  self.assertEqual(ms,[0,1,2])
  self.assertEqual(ws,[.25,.25,.25])
  self.assertEqual(marginal([.5,.5],1),[1/3,1/3])
 def test_all_caps(self):
  for w in range(7):
   rng=random.Random(1234)
   for cap in range(7):
    for _ in range(50):self.assertLessEqual(sample_subset([.93]*w,cap,rng).bit_count(),cap)
 def test_marginal_identity_for_no_cap(self):
  self.assertEqual(marginal([.33,.5],4),[.33,.5])
  self.assertEqual(marginal([.33,.5],0),[0.,0.])
 def test_reserve_preserves_clock(self):
  m=Model();p=Policy(m,1.,2.,.25);s=State();s.advance(0,[(i,5000) for i in range(5)])
  for t in range(10,1000,10):
   n=p.sample(s,t,(120,2),random.Random(t))
   self.assertEqual(n,[(5,0)]);s.advance(t,n)
  n=p.sample(s,5000,(120,1),random.Random(123));self.assertTrue(n)
  self.assertLessEqual(sum(d>0 for _,d in n),5)
 def test_exact_tail_release(self):
  s=State();s.advance(0,[(0,25)])
  self.assertEqual(s.occupied(24),1);self.assertEqual(s.occupied(25),0)
 def test_duration_tilt_no_shortening(self):
  m=Model();p=Policy(m,.5,2.,0.)
  self.assertAlmostEqual(p._duration(('all',))[5]/p._duration(('all',))[0],2.)
  self.assertAlmostEqual(p._binary(('all',)),1/3)
 def test_inference_pure_rng(self):
  def simulate():
   m=Model();policy=Policy(m,.6,1.5,.25);s=State();r=random.Random(50);ans=[]
   for t in range(0,10000,50):
    n=policy.sample(s,t,(500,2),r);s.advance(t,n);ans.append(n)
    self.assertTrue(n);self.assertLessEqual(BITS[s.occupied(t)],5)
   return ans
  self.assertEqual(simulate(),simulate())
 def test_group_split(self):
  f,c=training_manifest();self.assertEqual((len(f),len(c)),(191,72));self.assertFalse({r['song_group'] for r in f}&{r['song_group'] for r in c})
 def test_group_score_reference(self):
  st=State();p=Extra();p.reset();p.update(0,[(0,0),(1,600)],st);a=p.report()
  self.assertEqual(score(err(a,a)),0.);self.assertEqual(a['ln_bins'],[0.,0.,0.,1.,0.,0.])
 def test_unchanged_old_model(self):
  self.assertEqual(sha(BASE/'candidate.json.gz'),FULL_SHA)
 def test_duration_support(self):
  model=Model();p=Policy(model,.6,2.,.25);prob=p._duration(('all',))
  self.assertTrue(all(v>0 for v in prob))
  self.assertEqual(p.m.reps,model.reps)
if __name__=='__main__':unittest.main(verbosity=2)
