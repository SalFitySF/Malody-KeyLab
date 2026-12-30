"""Synthetic-only independent comparator, no source reads."""
import copy
import itertools
import json
import random
import subprocess
import sys
import unittest
from pathlib import Path

import phrase_join as m

def mk(t,mask,mirrorable=True,link=False,ends=None):
    r={'t':t,'m':mask}
    if ends is not None:
        r['ends']=ends
    return {'mirrorable':mirrorable,'linked_to_previous':link,'rows':[r]}

def tuple_label(x):
    return x['reflections'],x['finger_join_deficit'],x['hand_pair_join_potential']

def brute(phrases,T,H,budget,preserve_left):
    """Independent assignment enumeration. Expand entire geometry and then
    score lane interval gaps / all cross-phrase head pairs directly."""
    base_left=sum(sum(bool(r['m']&(1<<k)) for k in (0,1))
                  for p in phrases for r in p['rows'])
    overhang=[]
    past_tails=[]
    for p in phrases:
        overhang.append(any(x>=p['rows'][0]['t'] for x in past_tails))
        past_tails.extend(x for r in p['rows'] for x in r.get('ends',[None]*4) if x is not None)
    valid=set()
    feasible=0
    for bits in itertools.product((0,1),repeat=len(phrases)):
        if sum(bits)>budget:continue
        seq=[[] for _ in range(4)]
        all_heads=[]
        allowed=True
        nleft=0
        for i,(bit,p) in enumerate(zip(bits,phrases)):
            if bit and (not p['mirrorable'] or overhang[i] or any(any(x is not None for x in r.get('ends',[None]*4)) for r in p['rows'])):
                allowed=False;break
            if p.get('linked_to_previous',False) and bit!=bits[i-1]:
                allowed=False;break
            for r in p['rows']:
                for k in range(4):
                    if not r['m']&(1<<k):continue
                    lane=k if not bit else 3-k
                    e=r.get('ends',[None]*4)[k]
                    nleft+=lane<2
                    seq[lane].append((r['t'],r['t'] if e is None else e,i))
                    all_heads.append((r['t'],lane//2,i))
        if not allowed or preserve_left and nleft!=base_left:continue
        F,G=0,0
        for a in seq:
            for u,v in zip(a,a[1:]):
                if u[1]>=v[0]:allowed=False;break
                if u[2]!=v[2]:F+=max(0,T-(v[0]-u[1]))
            if not allowed:break
        if not allowed:continue
        for u,v in itertools.combinations(all_heads,2):
            if u[2]!=v[2] and u[1]==v[1]:
                G+=max(0,H-abs(v[0]-u[0]))
        feasible+=1
        valid.add((sum(bits),F,G))
    front=sorted(a for a in valid if not any(b!=a and all(x<=y for x,y in zip(b,a)) for b in valid))
    return front,feasible

def internal_signature(rows,reflected,T=100,H=250):
    """Separate witness of exact shape under reflection; absolute direction
    deliberately not invariant. Signed pair displacements globally negate."""
    lane_rows=[]
    for r in rows:
        lanes=[k for k in range(4) if r['m']&(1<<k)]
        if reflected:lanes=sorted(3-k for k in lanes)
        lane_rows.append((r['t'],lanes))
    a=[(t,l) for t,L in lane_rows for l in L]
    shape=[(t, len(L), sorted(abs(i-j) for i,j in itertools.combinations(L,2))) for t,L in lane_rows]
    lane_pair_signature=sorted((x[0]-y[0],abs(x[1]-y[1]),x[1]//2==y[1]//2) 
                               for x,y in itertools.combinations(a,2))
    fingers=[]
    for lane in range(4):
        ts=[t for t,l in a if l==lane]
        fingers.extend(max(0,T-(v-u)) for u,v in zip(ts,ts[1:]))
    Hsum=sum(max(0,H-abs(u[0]-v[0])) for u,v in itertools.combinations(a,2) if u[1]//2==v[1]//2)
    return shape,lane_pair_signature,sorted(fingers),Hsum

class Contract(unittest.TestCase):
    def compare(self,P,T=100,H=250,budget=4,preserve=False):
        o=m.evaluate(P,T=T,H=H,max_reflections=budget,preserve_left=preserve)
        exp,n=brute(P,T,H,budget,preserve)
        self.assertEqual([tuple_label(x) for x in o['pareto']],exp)
        self.assertIn(tuple_label(o['baseline']),exp)
        for c,d in enumerate(o['componentwise_lower_envelope_not_joint']):
            feasible=[p for p in exp if p[0]<=c]
            self.assertEqual(d,dict(max_reflections=c,
                minimum_finger_join_deficit=min(p[1] for p in feasible),
                minimum_hand_pair_join_potential=min(p[2] for p in feasible)))
        return o,n
    def test_positive_greedy_budget(self):
        P=m.demo_request()['phrases']
        o,n=self.compare(P,T=100_000,H=250_000,budget=1)
        self.assertEqual(n,3)
        self.assertEqual(tuple_label(o['baseline']),(0,120_000,920_000))
        self.assertEqual(tuple_label(o['greedy']),(1,120_000,840_000))
        self.assertEqual([tuple_label(x) for x in o['pareto']],[(0,120_000,920_000),(1,0,80_000)])
    def test_stair_jack_chord_shape(self):
        for R in [[{'t':i*40,'m':1<<i} for i in range(4)],
                  [{'t':i*35,'m':2} for i in range(5)],
                  [{'t':i*45,'m':v} for i,v in enumerate([3,6,12,9,5,15])]]:
            self.assertEqual(internal_signature(R,False),internal_signature(R,True))
            o,n=self.compare([{'mirrorable':True,'rows':R}],budget=1)
            self.assertEqual([tuple_label(x) for x in o['pareto']],[(0,0,0)])
    def test_negative_rest_and_locks(self):
        p=[mk(0,3),mk(250,3)]
        self.assertEqual([tuple_label(x) for x in self.compare(p)[0]['pareto']],[(0,0,0)])
        p=[mk(0,3,False),mk(40,3,False)]
        self.assertEqual([tuple_label(x) for x in self.compare(p)[0]['pareto']],[(0,120,840)])
        self.assertEqual(len(self.compare([mk(0,3),mk(40,3)],budget=0)[0]['pareto']),1)
    def test_negative_intended_repetition(self):
        a=[mk(0,3),mk(40,3)]
        self.assertEqual([tuple_label(x) for x in self.compare(a,budget=2)[0]['pareto']],[(0,120,840),(1,0,0)])
        a[1]['linked_to_previous']=True
        o,n=self.compare(a,budget=2)
        self.assertEqual(n,2)
        self.assertEqual([tuple_label(x) for x in o['pareto']],[(0,120,840)])
        a[1]['mirrorable']=False
        o,n=self.compare(a,budget=2)
        self.assertEqual(n,1)
        self.assertEqual([tuple_label(x) for x in o['pareto']],[(0,120,840)])
    def test_optional_global_total(self):
        a=[mk(0,3),mk(40,3)]
        self.assertEqual([tuple_label(x) for x in self.compare(a,preserve=True)[0]['pareto']],[(0,120,840)])
        b=[mk(0,3,False),mk(40,3),mk(600,12,False),mk(640,12)]
        o,n=self.compare(b,budget=2,preserve=True)
        self.assertEqual([tuple_label(x) for x in o['pareto']],[(0,240,1680),(2,0,0)])
    def test_ln_occupancy(self):
        # At 40 mirror lane 1 -> 2; lane 2 held. Original lane 1 legal.
        # At 100 mirror lane 1 -> 2 lands exactly on that LN tail, also illegal.
        for time in [40,100]:
            p=[mk(0,6,True,ends=[None,None,100,None]),mk(time,2)]
            o,n=self.compare(p,budget=2)
            self.assertEqual(n,1)
            self.assertEqual(len(o['pareto']),1)
        # No occupied-lane collision after reflection, but it would transfer
        # the accompaniment onto the held hand. Both timelines remain locked.
        p=[mk(0,4,True,ends=[None,None,100,None]),mk(40,1)]
        o,n=self.compare(p,budget=2)
        self.assertEqual(n,1)
        self.assertEqual(tuple_label(o['pareto'][0]),(0,0,0))
        # True release gap 20, not head gap 120.
        p=[mk(0,4,True,ends=[None,None,100,None]),mk(120,4)]
        o,n=self.compare(p,budget=1)
        self.assertEqual(tuple_label(o['baseline']),(0,80,130))
        self.assertEqual(tuple_label(o['pareto'][-1]),(1,0,0))
    def test_thresholds_and_empty(self):
        o,n=self.compare([mk(0,1,False),mk(100,1,False)])
        self.assertEqual(tuple_label(o['baseline']),(0,0,150))
        self.compare([])
    def test_invalid_and_capped(self):
        for p in [[mk(0,0)], [mk(0,16)], [mk(0,True)], [mk(-1,1)], [mk(m.MAX_CLOCK+1,1)],
                  [mk(0,1),mk(0,2)], [mk(0,1,ends=[10,1,None,None])],
                  [mk(0,1,ends=[10,None,None,None]),mk(10,1)],
                  [mk(0,1,link=True)], [mk(0,1,mirrorable=1)],
                  [{'rows':[],'mirrorable':True}], [{'rows':[{'t':0,'m':1,'extra':1}],'mirrorable':True}]]:
            with self.assertRaises(m.Invalid):
                m.evaluate(p)
        with self.assertRaises(m.ResourceLimit):
            m.evaluate([mk(0,3),mk(40,3)],work_limit=1)
        with self.assertRaises(m.ResourceLimit):
            m.evaluate([mk(0,3),mk(40,3)],label_limit=1)
        with self.assertRaises(m.Invalid):m.evaluate([mk(0,1)],max_reflections=-1)
        with self.assertRaises(m.Invalid):m.evaluate([mk(0,1)],T=0)
    def test_seeded_exact(self):
        rng=random.Random(20261231); cases=0; assignments=0
        for _ in range(120):
            P=[]
            t=0; release=[-1]*4
            for i in range(rng.randint(1,7)):
                R=[]
                for __ in range(rng.randint(1,4)):
                    t+=rng.randint(15,190)
                    available=[k for k in range(4) if release[k]<t]
                    if not available:
                        t=max(release)+1
                        available=list(range(4))
                    ls=rng.sample(available,rng.randint(1,len(available)))
                    ends=[None]*4
                    for l in ls:
                        if rng.random()<.12:
                            ends[l]=t+rng.randint(20,180)
                        release[l]=ends[l] if ends[l] is not None else t
                    R.append({'t':t,'m':sum(1<<l for l in ls),'ends':ends})
                P.append({'rows':R,'mirrorable':rng.random()<.8,'linked_to_previous':i>0 and rng.random()<.2})
            for preserve in (False,True):
                o,n=self.compare(P,T=rng.choice([65,80,100,130]),H=rng.choice([150,250,500]),
                                 budget=rng.randint(0,len(P)),preserve=preserve)
                self.assertTrue(o['advisory_only'] and o['no_chart_changes'])
                cases+=1;assignments+=n
        print('Independent full enumeration: %d comparisons, %d feasible assignments'%(cases,assignments),flush=True)
        self.assertEqual(cases,240)
    def test_cli_and_input_immutable(self):
        p=m.demo_request(); frozen=copy.deepcopy(p)
        self.assertEqual(m.request(p),m.request(frozen));self.assertEqual(p,frozen)
        path=str(Path(m.__file__).resolve())
        r=subprocess.run([sys.executable,'-B',path,'--stdin'],input=json.dumps(p),text=True,capture_output=True)
        self.assertEqual(r.returncode,0);self.assertEqual(json.loads(r.stdout),m.request(p))
        r=subprocess.run([sys.executable,'-B',path,'--stdin'],input='{"private_name":"never_echo"}',text=True,capture_output=True)
        self.assertEqual(r.returncode,2);self.assertNotIn('never_echo',r.stdout+r.stderr)
if __name__=='__main__':unittest.main(verbosity=2)
