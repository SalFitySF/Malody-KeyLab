"""All fixtures manufactured from scratch. No file, audio, corpus or song input."""
import copy,itertools,json,random,subprocess,sys,unittest
from pathlib import Path
from fractions import Fraction as F
from keylab import timing_pressure as m
R,Q=m.Row,m.Cue
SCRIPT='keylab.timing_pressure'

def run(*args,body=None):
    p=subprocess.run([sys.executable,'-B','-m',SCRIPT,*args],input=json.dumps(body) if body is not None else None,
                     text=True,capture_output=True)
    return p.returncode,json.loads(p.stdout)
def cue(rows,side=0,kind='one_hand',strength=1):
    return Q(rows[0].t,rows[-1].t+1,kind,side,frozenset(r.t for r in rows),'synthetic cue',strength)
def simple(tps=(120,),at=0):
    return {'meta':{'mode':0,'mode_ext':{'column':4}},'time':[{'beat':[i,0,1],'bpm':x}for i,x in enumerate(tps)],
            'note':[{'type':1,'sound':'not-read.wav','beat':[0,0,1],'offset':at}]}
def head(b,c,tail=None):return dict(beat=b,column=c,**({'endbeat':tail} if tail is not None else {}))

class Falsifiers(unittest.TestCase):
    def test_tempo_integral(self):
        c=m.Tempo([{'beat':[0,0,1],'bpm':120},{'beat':[1,1,2],'bpm':180},{'beat':[3,0,1],'bpm':60}])
        actual=[c.time(q) for q in (F(0),F(3,2),F(2),F(3),F(13,4),F(5))]
        self.assertEqual(actual,[0,750000,F(2750000,3),1250000,1500000,3250000])
    def test_bpm_change_between_ln_head_tail(self):
        x=simple((120,240));x['note'] += [head([0,1,2],0,[1,1,2]),head([1,1,4],1)]
        c=m.parse_mc(x);self.assertEqual(c.rows,(R(250000,(0,),((0,625000),)),R(562500,(1,))))
        self.assertEqual(m.stats(c.rows)['hand']['left']['holding_partner_press_count'],1)
    def test_offset_nonzero_bg_beat_and_negative_audio_pre_roll(self):
        x=simple((120,240),100);x['note'][0]['beat']=[1,0,1]
        x['note'] += [head([0,0,1],0),head([1,0,1],0),head([2,0,1],0)]
        c=m.parse_mc(x);self.assertEqual(c.time_shift_us,600000)
        self.assertEqual(c.preaudio_heads,2)
        self.assertEqual([c.audio_us(r.t)for r in c.rows],[-600000,-100000,150000])
    def test_negative_offset_correct_direction(self):
        x=simple((120,),-50);x['note'] += [head([0,0,1],1),head([0,1,5],1)]
        c=m.parse_mc(x)
        self.assertEqual([r.t for r in c.rows],[50000,150000])
    def test_midbeat_change_and_noninteger_bpm(self):
        c=m.Tempo([{'beat':[0,0,1],'bpm':100.5},{'beat':[1,1,4],'bpm':200.25}])
        self.assertEqual(c.time(F(2)),F(125,100)*60*m.US/F('100.5')+F(75,100)*60*m.US/F('200.25'))
    def test_reject_truly_invalid_clock(self):
        for tp in ([],[{'beat':[1,0,1],'bpm':120}],[{'beat':[0,0,1],'bpm':0}],
                   [{'beat':[0,0,1],'bpm':-1}],[{'beat':[0,0,1],'bpm':True}],
                   [{'beat':[0,0,1],'bpm':float('nan')}],
                   [{'beat':[0,0,1],'bpm':120},{'beat':[0,0,1],'bpm':150}],
                   [{'beat':[0,0,1],'bpm':90},{'beat':[2,0,1],'bpm':120},{'beat':[1,0,1],'bpm':140}]):
            with self.assertRaises(m.Invalid):m.Tempo(tp)
    def test_unsupported_timing_does_not_claim_format_error(self):
        with self.assertRaises(m.Unsupported):m.Tempo([{'beat':[0,0,1],'bpm':120,'stop':250}])
        x=simple();x['meta']['mode_ext']['column']=6
        self.assertEqual(run('--stdin',body=x)[0],3)
    def test_precision_collision_not_duplicate_label(self):
        x=simple();x['note']+=[head([0,0,1],0),head([0,1,2000000],1)]
        with self.assertRaises(m.Unsupported):m.parse_mc(x)
    def test_rationally_equal_beats_duplicate_fail(self):
        x=simple();x['note']+=[head([0,1,2],0),head([0,2,4],0)]
        with self.assertRaises(m.Invalid):m.parse_mc(x)
    def test_distinct_lanes_same_rational_time_legal(self):
        x=simple();x['note']+=[head([0,1,2],0),head([0,2,4],3)]
        self.assertEqual(m.parse_mc(x).rows,(R(250000,(0,3)),))
    def test_bad_tail_and_unreleased_lane(self):
        for other in (head([0,1,4],0,[0,1,8]),head([0,1,4],0,[0,1,4]),head([0,1,4],0)):
            x=simple();x['note']+=[head([0,0,1],0,[1,0,1]),other]
            with self.assertRaises(m.Invalid):m.parse_mc(x)
    def test_millisecond_bins_exact_boundaries_never_remove(self):
        gaps=[49000,50000,74999,75000,99999,100000,139999,140000,179999,180000,185000]
        times=list(itertools.accumulate([0]+gaps))
        rs=tuple(R(t,(0,))for t in times)
        self.assertEqual(m.propose(rs),rs)
        x=m.stats(rs)['all_same_lane_gaps']
        self.assertEqual(x['n'],11);self.assertEqual(list(x['pairs'].values()),[1,2,2,2,2,2])
    def test_variable_bpm_corresponding_intervals_no_flat_rule(self):
        x=simple((100,200))
        x['note'] += [head([0,j,4],0)for j in range(4)]+[head([1,j,4],0)for j in range(4)]
        c=m.parse_mc(x);p=m.stats(c.rows)
        self.assertEqual(p['all_same_lane_gaps']['pairs']['140-<180ms'],4)
        self.assertEqual(p['all_same_lane_gaps']['pairs']['75-<100ms'],3)
        self.assertEqual(m.propose(c.rows),c.rows);self.assertEqual(p['heads'],8)
    def test_valid_but_held_one_finger_with_rapid_partner(self):
        rs=(R(0,(0,),((0,1000000),)),)+(tuple(R(i*95000,(1,))for i in range(1,11)))+(R(1000000,(0,1)),R(1020000,(0,)))
        p=m.stats(rs);left=p['hand']['left']
        self.assertEqual(left['holding_partner_press_count'],10);self.assertEqual(left['rolling_peaks_of_press_while_partner_held']['1000'],10)
        self.assertEqual(left['samehand_hold_release_near_partner_head_50ms'],1);self.assertEqual(p['exact_release_restrike_review'],1)
        self.assertEqual(m.propose(rs),rs)
    def test_hold_end_tie_only_advisory(self):
        rs=(R(0,(0,),((0,200000),)),R(200000,(0,)),R(220000,(0,)))
        x=m.stats(rs);self.assertEqual(x['exact_release_restrike_review'],1);self.assertTrue(x['hard_valid'])
        self.assertEqual(x['hand']['left']['release_to_same_lane_head_gaps']['pairs']['<50ms'],1)
    def test_held_mate_other_hand_distinction(self):
        rs=(R(0,(0,3),((0,400000),(3,400000))),R(100000,(1,2)),R(500000,(1,2)))
        p=m.stats(rs)
        for h in ('left','right'):
            self.assertEqual(p['hand'][h]['holding_partner_press_count'],1)
            self.assertEqual(p['hand'][h]['opposite_hand_held_while_press_count'],1)
    def test_rolling_burst_crosses_integer_second(self):
        rs=tuple(R(t,(0,1))for t in range(750000,1250000,50000))
        left=m.stats(rs)['hand']['left']
        self.assertEqual(left['aligned_1s_peak_heads'],10)
        self.assertEqual(left['peak_heads_rolling']['500'],20)
        self.assertEqual(left['peak_heads_rolling']['1000'],20)
        self.assertEqual(left['heads'],20)
    def test_sustained_pressure_more_than_a_second_not_erased(self):
        rs=tuple(R(t,(0,1))for t in range(100000,4900000,50000))
        p=m.stats(rs);left=p['hand']['left']
        self.assertEqual(left['peak_heads_rolling']['1000'],40);self.assertEqual(left['peak_heads_rolling']['3000'],120)
        self.assertEqual(left['heads'],192);self.assertEqual(p['hand']['right']['heads'],0);self.assertEqual(m.propose(rs),rs)
    def test_rolling_peak_brute_force_half_open_boundary_and_duplicates(self):
        gen=random.Random(83485)
        for iteration in range(60):
            ts=sorted(gen.randrange(0,50)*25000 for _ in range(gen.randrange(1,30)))
            for w in (25000,100000,250000,500000,1000000):
                oracle=max(sum(u<=t<u+w for t in ts) for u in ts)
                self.assertEqual(m.ordered_windows(ts,w),oracle)
    def test_unshifted_rolling_peak_independent_of_arbitrary_audio_offset(self):
        ts=[985000,985000,995000,1005000,1500000]
        self.assertNotEqual(m.nonrolling(ts,1000000),m.nonrolling([t+35000 for t in ts],1000000))
        self.assertEqual(m.ordered_windows(ts,1000000),m.ordered_windows([t+35000 for t in ts],1000000))
    def test_mirror_equivariance_multi_kind_mixed_holds(self):
        rs=(R(0,(0,),((0,400000),)),)+tuple(R(t,(2 if i%2 else 1,))for i,t in enumerate(range(80000,920000,85000)))
        cues=(cue(rs[:4],0,'one_hand'),cue(rs[4:8],1,'burst'),cue(rs[8:],0,'stamina'))
        alt=m.propose(rs,cues)
        self.assertEqual(m.propose(m.mirror(rs),m.mirror_cues(cues)),m.mirror(alt))
        self.assertTrue(all(r.t==s.t and r.holds==s.holds and len(r.cols)==len(s.cols) for r,s in zip(rs,alt)))
        self.assertEqual(m.stats(rs)['hand']['left'],m.stats(m.mirror(rs))['hand']['right'])
    def test_mirror_random_tied_candidates_no_orientation_bias(self):
        gen=random.Random(9252)
        for _ in range(90):
            ts=list(itertools.accumulate(gen.randrange(50,185)*1000 for _ in range(45)))
            rs=tuple(R(t,tuple(sorted(gen.sample(range(4),gen.randint(1,4)))))for t in ts)
            cues=tuple(cue(rs[i:i+10],gen.randrange(2),gen.choice(('one_hand','burst','stamina')),gen.choice((.15,.25,.6,1))) for i in (0,15,35))
            self.assertEqual(m.propose(m.mirror(rs),m.mirror_cues(cues)),m.mirror(m.propose(rs,cues)))
    def test_no_force_symmetry_or_ceiling_even_with_cue(self):
        rs=tuple(R(t,(0,1))for t in range(0,1000000,50000));alt=m.propose(rs,(cue(rs),))
        self.assertEqual(m.stats(alt)['hand']['right']['heads'],0)
        self.assertEqual(m.stats(alt)['hand']['left']['peak_heads_rolling']['1000'],40)
        self.assertEqual([r.t for r in rs],[r.t for r in alt])
    def test_unanchored_inputs_not_changed_and_no_forced_new_onsets(self):
        rs=tuple(R(i*95000,(i%4,))for i in range(50))
        c=Q(rs[2].t,rs[-1].t+1,'burst',0,frozenset((rs[2].t,rs[3].t,rs[22].t)),'explicit attacks')
        a=m.propose(rs,(c,))
        self.assertTrue(all(x.t==y.t and len(x.cols)==len(y.cols) and (x==y or x.t in c.anchors) for x,y in zip(rs,a)))
        self.assertEqual(m.propose(rs),rs)
        c2=Q(c.lo,c.hi,c.kind,c.hand,frozenset([5]),'unanchored time')
        with self.assertRaises(m.Invalid):m.propose(rs,(c2,))
    def test_fast_graded_score_not_binary_gap_cut(self):
        ys=[m.closeness(x)for x in (50000,75000,100000,140000,179000,180000)]
        self.assertTrue(all(0<y<=1 for y in ys));self.assertEqual(len(set(ys)),6)
        self.assertLess(abs(ys[-1]-ys[-2]),.01)
    def test_synthetic_demo_cli(self):
        code,d=run('--demo');self.assertEqual(code,0)
        self.assertTrue(d['mirror_test_equal']);self.assertTrue(d['no_added_or_deleted_rows'])
        self.assertEqual(d['timeline']['timeline']['BPM_changes'],1)
        self.assertEqual(d['cross_second_after']['hand']['left']['heads'],10)
    def test_stdin_cli_prints_only_aggregate(self):
        code,d=run('--stdin',body=m.synthetic_chart());self.assertEqual(code,0)
        self.assertNotIn('cols',json.dumps(d));self.assertNotIn('endbeat',json.dumps(d));self.assertEqual(d['metrics']['heads'],8)
    def test_stdin_cli_invalid_duplicate_unsupported_modes_distinguished(self):
        x=simple();x['note']+=[head([0,0,1],2),head([0,0,1],2)]
        code,d=run('--stdin',body=x);self.assertEqual(code,2);self.assertEqual(d['status'],'invalid')
        x['meta']['mode_ext']['column']=5
        code,d=run('--stdin',body=x);self.assertEqual(code,3);self.assertEqual(d['status'],'unsupported')

if __name__=='__main__':unittest.main(verbosity=2)
