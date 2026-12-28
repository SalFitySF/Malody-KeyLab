import unittest
from audit import process,fit_only
def event(t,*notes,bpm=120):
 return (t,(60000/bpm,0),notes)
class TestCoverage(unittest.TestCase):
 def test_full_six_and_exact_rehead(self):
  a=[event(0,*[(i,100+i*100) for i in range(6)]),event(100,(0,0))]
  q,m=process(a);self.assertEqual(q['full_after'],1);self.assertEqual(q['full_same_row_six_new_ln'],1);self.assertEqual(q['full_release_head_exact'],1);self.assertEqual(q['full_release_head_within50ms'],1)
 def test_gradual_distinct(self):
  q,_=process([event(0,(0,100),(1,200),(2,300)),event(50,(3,350),(4,450),(5,550)),event(120,(0,0))])
  self.assertEqual((q['full_after'],q['full_formed_gradual'],q['full_same_row_six_new_ln'],q['full_release_head_within50ms']), (1,1,0,1))
 def test_staggered_release(self):
  q,_=process([event(0,(0,150),(1,300),(2,450)),event(150,(0,0)),event(300,(1,0)),event(450,(2,0))])
  self.assertEqual(q['release_adjacent_pair'],2);self.assertEqual(q['release_stair_triplet'],1);self.assertEqual(q['release_stair_triplet_all_rehead50'],1)
  self.assertEqual(q['tail_rehead_exact'],3)
 def test_coincident_end_not_staircase(self):
  q,_=process([event(0,(0,150),(4,150),(1,300),(2,450)),event(150,(0,0)),event(300,(1,0)),event(450,(2,0))])
  self.assertEqual(q['release_stair_triplet'],0)
 def test_short_long_mixed(self):
  q,m=process([event(0,(0,0),(1,100),(2,500)),event(500,(3,0),bpm=180),event(4000,(0,0))])
  self.assertEqual(q['windows'],1);self.assertEqual(m['B0D0']['mixed'],1);self.assertEqual(m['B0D0']['mixed_tempo_cross'],1)
 def test_strict_three_while_two_hold(self):
  a=[event(0,(0,1000),(1,1000),(2,10))]+[event(i*50,(2,10)) for i in range(1,12)]
  a += [event(600,(2,0),(3,0),(4,0)),event(650,(2,0)),event(700,(2,0)),event(750,(5,0))]
  q,_=process(a);self.assertEqual(q['high_ln_strict_triple'],1);self.assertEqual(q['high_ln_strict_active2_triple'],1)
 def test_split_fit_only(self):
  a=fit_only();self.assertEqual(len(a),191);self.assertEqual(len({r['song_group'] for r in a}),81)
if __name__=='__main__':unittest.main(verbosity=2)
