import math,random,unittest
from pathlib import Path
from corpus import parse,load_old,manifests
from model import *
from evaluate import Profile
from run import HERE
def toy(timing='',events='0,192,0,128,0,250:0:0:0:0:\n511,192,125,1,0,0:0:0:0:\n0,192,250,1,0,0:0:0:0:'):
 return ('osu file format v14\n[General]\nMode:3\nSpecialStyle:0\n[Difficulty]\nCircleSize:6\n[TimingPoints]\n0,500,4,1,0,100,1,0\n'+timing+'\n[HitObjects]\n'+events).encode()
class Boundaries(unittest.TestCase):
 def test_release_exact(self):
  a=parse(toy());s=State()
  for t,bp,notes in a:
   self.assertFalse(s.occupied(t)&sum(1<<c for c,n in notes));s.advance(t,notes)
  self.assertEqual(a[-1][-1],((0,0),))
 def test_same_column_overlap_detected(self):
  with self.assertRaises(ValueError):parse(toy(events='0,192,0,128,0,250:0:0:0:0:\n0,192,249,1,0,0:0:0:0:'))
 def test_duplicate(self):
  with self.assertRaises(ValueError):parse(toy(events='85,192,4,1,0,0:0:0:0:\n11,192,4,1,0,0:0:0:0:'))
 def test_nonpositive_tail(self):
  with self.assertRaises(ValueError):parse(toy(events='0,192,250,128,0,250:0:0:0:0:'))
 def test_mode_and_special(self):
  for before,after in ((b'Mode:3',b'Mode:0'),(b'CircleSize:6',b'CircleSize:7'),(b'SpecialStyle:0',b'SpecialStyle:1')):
   with self.assertRaises(ValueError):parse(toy().replace(before,after))
 def test_red_time_causal(self):
  self.assertEqual(parse(toy()),parse(toy(timing='10000,120,4,1,0,100,1,0')))
  self.assertEqual(parse(toy()),parse(toy(timing='125,-50,4,1,0,100,0,0')))
 def test_whitebox_free_lanes(self):
  for occ in range(64):
   p=legalize(tuple([1/63]*63),occ)
   self.assertAlmostEqual(sum(p),float(occ!=63))
   self.assertTrue(all(not v for m,v in enumerate(p) if not m or m&occ))
 def test_global_baseline_and_specific_context(self):
  m=Model();a=parse(toy());p=m.lane.prob(('all',));self.assertAlmostEqual(max(p),1/63);m.update(a);m.finish()
  self.assertGreater(m.lane.prob(('all',))[0],m.lane.prob(('all',))[62]);self.assertEqual(m.summary['ln_heads'],1)
 def test_fully_held_rest(self):
  m=Model();s=State();s.advance(0,tuple((i,1000) for i in range(6)))
  self.assertEqual(m.sample(s,400,(500,0),random.Random(3)),[]);s.advance(400,[])
  self.assertEqual(len(m.sample(s,1000,(500,0),random.Random(3)))>0,True)
 def test_pairs_and_hand_diagnostics(self):
  p=Profile();p.reset();z=State();v=[(0,0),(2,0),(3,0),(5,0)];p.update(100,v,z)
  d=p.report();self.assertEqual(d['left13_per_emitted_row'],1);self.assertEqual(d['right46_per_emitted_row'],1);self.assertEqual(d['p95_peak_hand_in_preceding_1s'],2)
 def test_fold_and_old_model_integrity(self):
  m=manifests();self.assertEqual(len(m['validation']),57);old=Old(load_old());self.assertAlmostEqual(sum(old.prob(3,1)),1.,12)
  self.assertNotEqual(old.prob(2,1),old.prob(3,1))
 def test_model_load_and_repeatable_decode(self):
  m=Model.load(HERE/'candidate.json.gz');self.assertEqual(m.summary['charts'],263)
  def roll():
   r=random.Random(300);s=State();ans=[]
   for t in range(0,3000,75):
    ns=m.sample(s,t,(500,0),r);ans.append(ns);s.advance(t,ns)
   return ans
  self.assertEqual(roll(),roll());self.assertEqual(m.reps,[83,172,333,632,1333,2752])
 def test_window_starts_with_no_future(self):
  s=State();s.advance(10,[(0,300),(3,0)]);x=s.view(125,(500,2));s2=State();s2.advance(10,[(0,300),(3,0)])
  self.assertEqual(x,s2.view(125,(500,2)));self.assertEqual(x[0],9);self.assertEqual(x[7],1)
 def test_holds_end_on_right_boundary(self):
  s=State();s.advance(0,[(0,100),(5,1000)]);self.assertEqual(s.occupied(99),33);self.assertEqual(s.occupied(100),32);self.assertEqual(s.occupied(1000),0)
 def test_duration_bins_edges(self):
  self.assertEqual([bucket(x) for x in (1,124,125,249,250,499,500,999,1000,1999,2000,5000)],[0,0,1,1,2,2,3,3,4,4,5,5])
if __name__=='__main__':unittest.main(verbosity=2)
