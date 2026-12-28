import math,random,unittest
from diagnostics import *
class JointTests(unittest.TestCase):
 def test_all_six_hold_one_releases(self):
  # six simultaneous LN; one ends by next onset. No taps forced.
  reps=[100,200,400,700,1500,2800];st=State()
  ws=[(0,1,0,0,0,0,0)]+[(0,0,1,0,0,0,0)]*5
  ns,guard=draw_joint(st,0,100,list(range(6)),ws,reps,random.Random(7),True)
  self.assertTrue(guard);self.assertEqual(len(ns),6);self.assertTrue(all(n>0 for c,n in ns));st.advance(0,ns)
  self.assertEqual(st.occupied(99),63);self.assertEqual(st.occupied(100),62)
  next_notes,conditioned=draw_joint(st,100,250,[0],[(1,0,0,0,0,0,0)],reps,random.Random(8),True)
  self.assertEqual(next_notes,[(0,0)]);st.advance(100,next_notes)
 def test_prior_holds_all_six_valid(self):
  st=State();st.advance(0,[(i,100 if i==0 else 500) for i in range(5)])
  reps=[100,200,400,700,1500,2800];ns,conditioned=draw_joint(st,50,100,[5],[(0,0,0,0,1,0,0)],reps,random.Random(8),True)
  self.assertFalse(conditioned);st.advance(50,ns);self.assertEqual(st.occupied(50),63);self.assertFalse(st.occupied(100)&1)
 def test_impossible_joint_rejected(self):
  st=State();reps=[100,200,400,700,1500,2800]
  with self.assertRaises(ValueError):draw_joint(st,0,100,list(range(6)),[(0,0,1,0,0,0,0)]*6,reps,random.Random(7),True)
 def test_joint_forbids_unsafe_only(self):
  st=State();reps=[100,200,400,700,1500,2800];weights=[(.05,.05,0,0,0,.9,0)]*6;r=random.Random(101)
  got=0
  for _ in range(250):
   ns,c=draw_joint(st,0,100,list(range(6)),weights,reps,r,True)
   self.assertTrue(c);self.assertTrue(any(d<=100 for _,d in ns));got+=int(all(d>0 for _,d in ns))
  self.assertGreater(got,10)
 def test_conditional_probabilities(self):
  # two iid Bernoulli(.5 safe); conditioning on >=1 safe yields exactly three equal outcomes.
  r=random.Random(103);want={(0,0),(0,1),(1,0)};cnt=Counter()
  for _ in range(2000):cnt[tuple(first_safe_product([[.5,.5]]*2,[[True,False]]*2,r))]+=1
  self.assertEqual(set(cnt),want)
  for n in cnt.values():self.assertLess(abs(n/2000-1/3),.04)
 def test_last_row_unconstrained(self):
  st=State();reps=[100,200,400,700,1500,2800]
  ns,cond=draw_joint(st,0,None,list(range(6)),[(0,0,1,0,0,0,0)]*6,reps,random.Random(7),True)
  self.assertFalse(cond);self.assertEqual(ns,[(i,200) for i in range(6)])
 def test_future_is_clock_only(self):
  st=State();m=Model();r=random.Random(8);d=Decoder(m,guard=True)
  for t in range(0,10000,20):
   ns=d.sample(st,t,(500,2),t+20,r);self.assertTrue(ns);st.advance(t,ns);self.assertNotEqual(st.occupied(t+20),63)
 def test_one_feature_intervention(self):
  st=State();st.advance(0,[(1,100),(4,0)]);v=st.view(50,(500,2));x=set_ls(v,0)
  self.assertEqual([i for i,(a,b) in enumerate(zip(v,x)) if a!=b],[9]);self.assertEqual(st.occupied(50),2)
 def test_split_no_repeat(self):
  fit,cal=group_split();self.assertEqual((len(fit),len(cal)),(191,72));self.assertEqual(len({r['song_group'] for r in fit}),81)
  self.assertFalse({r['song_group'] for r in fit}&{r['song_group'] for r in cal})
 def test_fit_hash(self):self.assertEqual(sha(FIT),FIT_SHA)
if __name__=='__main__':unittest.main(verbosity=2)
