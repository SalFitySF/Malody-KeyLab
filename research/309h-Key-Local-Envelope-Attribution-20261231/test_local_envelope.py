"""Independent synthetic enumeration and exposure comparison; no data access."""
import copy
from dataclasses import dataclass
from fractions import Fraction
import itertools
import json
import random
import subprocess
import sys
import time
import unittest
from pathlib import Path

import local_envelope as m

def row(t,mask,fixed=None,ends=None):
    r={'t':t,'mask':mask}
    if fixed is not None:r['fixed']=fixed
    if ends is not None:r['ends']=ends
    return r

def group_indices(keys):
    return [ [tuple(range(keys))],
             [tuple(range(keys//2)),tuple(range(keys//2,keys))],
             [(x,) for x in range(keys)] ]

def oracle(rows,keys,indices,tier):
    """Exhaustive choices for isolated window from original row list; derive
    per-lane occupancy by checking all previous LN tails (independent code).
    Return min/max group maximum heads for all three metrics.
    """
    choices=[]
    for i in indices:
        r=rows[i]
        width=r['mask'].bit_count()
        if tier==3:
            choices.append([r['mask']]);continue
        if tier==0:
            choices.append([sum(1<<k for k in c) for c in itertools.combinations(range(keys),width)])
            continue
        busy=set()
        for prev in rows[:i]:
            for k,e in enumerate(prev.get('ends',[None]*keys)):
                if e is not None and e>=r['t']:busy.add(k)
        fixed={k for k,e in enumerate(r.get('ends',[None]*keys)) if e is not None}
        if tier==2:fixed|={k for k in range(keys) if r.get('fixed',0)&(1<<k)}
        options=[k for k in range(keys) if k not in busy and k not in fixed]
        masks=[sum(1<<k for k in fixed|set(c)) for c in itertools.combinations(options,width-len(fixed))]
        assert masks
        choices.append(masks)
    minima=[float('inf')]*3;maxima=[0]*3;assignments=0
    for combo in itertools.product(*choices):
        counts=[sum(bool(mask&(1<<k)) for mask in combo) for k in range(keys)]
        a=[max(sum(counts[k] for k in g) for g in G) for G in group_indices(keys)]
        minima=[min(x,y) for x,y in zip(minima,a)]
        maxima=[max(x,y) for x,y in zip(maxima,a)]
        assignments+=1
    return minima,maxima,assignments

def all_oracle(rows,keys,indices):
    aa=[oracle(rows,keys,indices,k) for k in range(4)]
    floor=[[aa[k][0][j] for k in range(4)] for j in range(3)]
    ceil=[[aa[k][1][j] for k in range(4)] for j in range(3)]
    return floor,ceil,sum(x[2] for x in aa)

def ref_region(rows,keys,start,end,W,upper,lower):
    """One evaluation per integer u; event clocks are integral so exact area.
    Cache identical row subsets only, no Hall formula or event sweep.
    """
    peakf=[[0]*4 for _ in range(3)]
    peakc=[[0]*4 for _ in range(3)]
    area=[[0]*4 for _ in range(3)]
    cache={}
    evaluations=0
    for u in range(start,end):
        ix=tuple(i for i,r in enumerate(rows) if u-W<r['t']<=u)
        if ix not in cache:
            cache[ix]=all_oracle(rows,keys,ix)
            evaluations+=cache[ix][2]
        f,c,_=cache[ix]
        for j,key in enumerate(m.METRICS):
            for k in range(4):
                peakf[j][k]=max(peakf[j][k],f[j][k]);peakc[j][k]=max(peakc[j][k],c[j][k])
                if key in upper:area[j][k]+=max(0,1000*f[j][k]-upper[key])
    out={}
    def diction(values):return dict(zip(m.TIERS,values))
    def increment(values):
        return dict(zip(m.STAGE_NAMES,[values[0]]+[b-a for a,b in zip(values,values[1:])]))
    for j,key in enumerate(m.METRICS):
        v={'max_of_isolated_window_minimum_heads':diction(peakf[j]),
           'max_of_isolated_window_maximum_heads':diction(peakc[j])}
        if key in upper:
            z=[max(0,1000*x-upper[key]) for x in peakf[j]]
            v.update(upper_target_milliheads=upper[key],
                peak_excess_milliheads=diction(z),peak_excess_nested_increment=increment(z),
                excess_integral_millihead_microseconds=diction(area[j]),
                excess_integral_nested_increment=increment(area[j]))
        if key in lower:
            z=[max(0,lower[key]-1000*x) for x in peakc[j]]
            v.update(lower_requested_peak_milliheads=lower[key],
                 peak_shortfall_milliheads=diction(z),peak_shortfall_nested_increment=increment(z))
        out[key]=v
    return out,evaluations

def random_rows(rng,keys,n,duration):
    t=-1
    holds=[-1]*keys
    rows=[]
    for i,tt in enumerate(sorted(rng.sample(range(duration-3),n))):
        t=tt
        avail=[k for k in range(keys) if holds[k]<t]
        if not avail:continue
        ls=rng.sample(avail,rng.randint(1,len(avail)))
        ends=[None]*keys
        f=0
        for k in ls:
            if rng.random()<.12:
                ends[k]=min(duration,t+rng.randint(1,5));holds[k]=ends[k]
            if rng.random()<.25:f|=1<<k
        rows.append(row(t,sum(1<<k for k in ls),fixed=f,ends=ends))
    return rows

def one(rows,keys=4,duration=500,span=250,start=0,end=None,upper=None,lower=None):
    q={'span_us':span,'upper_mh':upper or {},'lower_peak_mh':lower or {}}
    return m.evaluate(keys=keys,duration_us=duration,rows=rows,start_us=start,end_us=end,
                      windows=[q],challenge_region=bool(lower))['window_results'][0]['metrics']

def reflect(rows,keys):
    def f(mask):return sum(1<<(keys-1-i) for i in range(keys) if mask&(1<<i))
    return [{**r,'mask':f(r['mask']),'fixed':f(r.get('fixed',0)),
             'ends':list(reversed(r.get('ends',[None]*keys)))} for r in rows]

class Contract(unittest.TestCase):
    def test_same_width_different_assignment(self):
        a=[row(i*100,3) for i in range(4)]
        b=[row(i*100,5) for i in range(4)]
        x=one(a,upper={'hand':3000})
        y=one(b,upper={'hand':3000})
        for tier in m.TIERS[:3]:
            self.assertEqual(x['hand']['max_of_isolated_window_minimum_heads'][tier],3)
            self.assertEqual(y['hand']['max_of_isolated_window_minimum_heads'][tier],3)
        self.assertEqual(x['hand']['max_of_isolated_window_minimum_heads']['observed'],6)
        self.assertEqual(y['hand']['max_of_isolated_window_minimum_heads']['observed'],3)
        self.assertGreater(x['hand']['excess_integral_nested_increment']['remaining_lane_relaxation_gap'],0)
        self.assertEqual(y['hand']['excess_integral_nested_increment']['remaining_lane_relaxation_gap'],0)
    def test_structural_chords_4k_6k(self):
        for keys in (4,6):
            rows=[row(i*30,(1<<keys)-1) for i in range(4)]
            z=one(rows,keys=keys,span=100,upper={'total':1000,'hand':1000,'finger':1000})
            for name,heads in zip(m.METRICS,(keys*4,keys*2,4)):
                self.assertTrue(all(x==heads for x in z[name]['max_of_isolated_window_minimum_heads'].values()))
                self.assertTrue(all(x==heads for x in z[name]['max_of_isolated_window_maximum_heads'].values()))
                self.assertEqual(z[name]['peak_excess_nested_increment']['width_grid'],1000*heads-1000)
                self.assertEqual(sum(z[name]['peak_excess_nested_increment'][x] for x in m.STAGE_NAMES[1:]),0)
    def test_ln_and_locks_separately(self):
        rows=[row(0,3,ends=[1000,1000,None,None])]+[row(i,12) for i in (500,600,700)]
        z=one(rows,duration=1001,span=250,start=700,end=701,upper={'hand':3000,'finger':2000})
        self.assertEqual(list(z['hand']['max_of_isolated_window_minimum_heads'].values()),[3,6,6,6])
        self.assertEqual(list(z['hand']['peak_excess_nested_increment'].values()),[0,3000,0,0])
        # The LN heads are outside this trailing window, but occupied lanes remain.
        self.assertEqual(list(z['finger']['max_of_isolated_window_minimum_heads'].values()),[2,3,3,3])
        p=[row(i*100,3,3) for i in range(4)]
        y=one(p,upper={'hand':3000})
        self.assertEqual(list(y['hand']['max_of_isolated_window_minimum_heads'].values()),[3,3,6,6])
        self.assertEqual(list(y['hand']['peak_excess_nested_increment'].values()),[0,0,3000,0])
    def test_lower_requested_peak_only(self):
        x=one([row(0,1)],span=50,lower={'hand':2500})
        self.assertEqual(list(x['hand']['peak_shortfall_nested_increment'].values()),[1500,0,0,0])
        y=one([row(0,1,1),row(50,4,4)],span=100,lower={'hand':2000})
        self.assertEqual(list(y['hand']['peak_shortfall_nested_increment'].values()),[0,0,1000,0])
        z=one([row(0,1)],span=50)
        self.assertNotIn('peak_shortfall_milliheads',z['hand'])
    def test_continuous_exposure_not_peak_cliff(self):
        x=one([row(0,1),row(99,1)],span=100,upper={'hand':1000})
        y=one([row(0,1),row(100,1)],span=100,upper={'hand':1000})
        self.assertEqual(x['hand']['peak_excess_milliheads']['observed'],1000)
        self.assertEqual(y['hand']['peak_excess_milliheads']['observed'],0)
        self.assertEqual(x['hand']['excess_integral_millihead_microseconds']['observed'],1000)
        self.assertEqual(y['hand']['excess_integral_millihead_microseconds']['observed'],0)
        a=one([row(0,1),row(99,1)],span=100,upper={'hand':1500})
        b=one([row(0,1),row(99,1)],span=100,upper={'hand':1750})
        self.assertEqual(a['hand']['excess_integral_millihead_microseconds']['observed'],500)
        self.assertEqual(b['hand']['excess_integral_millihead_microseconds']['observed'],250)
    def test_individually_feasible_not_joint(self):
        p=[row(0,1,1),row(60,1),row(120,4,4)]
        z=one(p,span=100,upper={'hand':1000})
        self.assertEqual(z['hand']['max_of_isolated_window_minimum_heads']['intent_fixed'],1)
        # First 2 heads would need opposite hands, as would last 2. But their
        # fixed endpoints are on opposite hands. One middle head cannot satisfy both.
        for k in range(4):
            x=copy.deepcopy(p);x[1]['mask']=1<<k
            o=one(x,span=100,upper={'hand':1000})
            self.assertEqual(o['hand']['max_of_isolated_window_minimum_heads']['observed'],2)
    def test_mirror_and_endpoints(self):
        for keys in (4,6):
            p=[row(0,1,ends=[190]+[None]*(keys-1)),row(70,1<<(keys-1)),row(200,3,1)]
            self.assertEqual(one(p,keys=keys,upper={'hand':2000,'finger':1000}),
                             one(reflect(p,keys),keys=keys,upper={'hand':2000,'finger':1000}))
        a=[row(0,1),row(50,1)]
        self.assertEqual(one(a,span=100,start=0,end=50)['total']['max_of_isolated_window_minimum_heads']['observed'],1)
        self.assertEqual(one(a,span=100,start=50,end=51)['total']['max_of_isolated_window_minimum_heads']['observed'],2)
        self.assertEqual(one([],span=100)['hand']['max_of_isolated_window_minimum_heads']['observed'],0)
    def test_invalid_caps_and_cli(self):
        c=m.demo_request();frozen=copy.deepcopy(c)
        self.assertEqual(m.request(c),m.request(frozen));self.assertEqual(c,frozen)
        for rows in [[row(0,0)],[row(0,16)],[row(0,True)],[row(-1,1)],[row(0,1),row(0,2)],
                     [row(0,1,2)],[row(0,1,ends=[10,None,None,None]),row(10,1)],
                     [row(0,1,ends=[None,None,None,None,None])],[row(0,1,ends=[None,10,None,None])]]:
            with self.assertRaises(m.Invalid):one(rows)
        with self.assertRaises(m.Invalid):
            m.evaluate(keys=4,duration_us=100,rows=[],windows=[{'span_us':5,'lower_peak_mh':{'hand':1000}}])
        with self.assertRaises(m.Invalid):
            m.evaluate(keys=4,duration_us=100,rows=[],windows=[{'span_us':5,'upper_mh':{'hand':1000},
                 'lower_peak_mh':{'hand':2000}}],challenge_region=True)
        with self.assertRaises(m.ResourceLimit):m.evaluate(**c,work_limit=1)
        path=str(Path(m.__file__).resolve())
        for s in ['{"keys":4,"rows":[],"rows":[]}', '{"keys":NaN}', '{"keys":'+'8'*6000+'}', '{"x":"private_opaque_marker"}']:
            p=subprocess.run([sys.executable,'-B',path,'--stdin'],input=s,text=True,capture_output=True)
            self.assertEqual(p.returncode,2)
            self.assertEqual(json.loads(p.stdout),{'status':'INVALID_OR_RESOURCE_LIMIT'})
    def test_decoded_rows_bridge(self):
        @dataclass(frozen=True)
        class Row:
            t:int
            cols:tuple
            holds:tuple=()
        rows=(Row(0,(0,2),((0,120),)),Row(60,(1,2)),Row(140,(0,3)))
        opts=dict(keys=4,duration_us=300,start_us=20,end_us=255,
                  windows=[{'span_us':80,'upper_mh':{'hand':1200}}])
        f=(4,2,0)
        expected=m.evaluate(rows=[row(0,5,4,[120,None,None,None]),row(60,6,2),
                                  row(140,9,0)],**opts)
        self.assertEqual(m.evaluate_decoded_rows(rows,fixed_masks=f,**opts),expected)
        self.assertEqual(rows[0].holds,((0,120),))
        with self.assertRaises(m.Invalid):
            m.evaluate_decoded_rows(rows,fixed_masks=[0],**opts)
        for rr in [Row(Fraction(1,2),(0,)),Row(1,(0,0)),Row(1,(4,)),
                   Row(1,(0,),((0,10),(0,11))),Row(1,(0,),((0,Fraction(5,2)),)),
                   Row(1,(0,),((1,5),))]:
            with self.assertRaises(m.Invalid):m.evaluate_decoded_rows([rr],**opts)
        with self.assertRaises(m.Invalid):
            m.evaluate_decoded_rows([Row(0,(0,),((0,60),)),Row(60,(0,))],**opts)
    def test_exhaustive_isolated_windows(self):
        rng=random.Random(309019);count=0;assignments=0
        for i in range(240):
            keys=4 if i%2==0 else 6
            p=random_rows(rng,keys,rng.randint(1,3),14)
            u=p[-1]['t'] if p else 0
            o=one(p,keys=keys,duration=14,span=14,start=u,end=u+1)
            F,C,n=all_oracle(p,keys,tuple(range(len(p))));assignments+=n;count+=1
            for j,k in enumerate(m.METRICS):
                self.assertEqual(list(o[k]['max_of_isolated_window_minimum_heads'].values()),F[j])
                self.assertEqual(list(o[k]['max_of_isolated_window_maximum_heads'].values()),C[j])
        print('isolated exact comparisons',count,'feasible assignments',assignments,flush=True)
        self.assertEqual(count,240)
    def test_integer_sweep_vs_direct_exposure(self):
        rng=random.Random(309020);count=0;assignments=0
        for i in range(80):
            keys=4 if i%2==0 else 6
            duration=15;p=random_rows(rng,keys,rng.randint(1,4),duration)
            start=rng.randrange(0,8);end=rng.randrange(start+1,duration+1)
            W=rng.randint(2,10)
            upper={k:rng.choice([0,700,1200,2500,4000]) for k in m.METRICS}
            lower={k:rng.randrange(upper[k]+1) for k in m.METRICS}
            a=one(p,keys=keys,duration=duration,span=W,start=start,end=end,upper=upper,lower=lower)
            b,n=ref_region(p,keys,start,end,W,upper,lower)
            assignments+=n;count+=1
            self.assertEqual(a,b)
        print('sweep exact comparisons',count,'feasible assignments',assignments,flush=True)
        self.assertEqual(count,80)

def scale():
    keys=6;t=0;P=[];releases=[-1]*keys
    masks=[1,2,5,9,21,42,3,12,24,51,63]
    for i in range(2048):
        t+=(35_000,50_000,70_000,95_000)[i%4]
        if i%64==0:t+=800_000
        desired=masks[i%len(masks)]
        free=sum(1<<k for k in range(keys) if releases[k]<t)
        v=desired&free
        if not v:v=free&-free
        assert v
        ends=[None]*keys
        if i%17==0:
            lane=(v&-v).bit_length()-1
            ends[lane]=t+250_000;releases[lane]=ends[lane]
        P.append(row(t,v,v if i%13==0 else 0,ends))
    D=max(t+1,max(releases))+1
    W=[{'span_us':w,'upper_mh':{'total':(w//1000)*14,'hand':(w//1000)*9,'finger':(w//1000)*5}}
       for w in (250_000,1_000_000,4_000_000,8_000_000)]
    now=time.monotonic()
    o=m.evaluate(keys=keys,duration_us=D,rows=P,windows=W)
    print(json.dumps({'rows':len(P),'keys':keys,'duration_us':D,'seconds':round(time.monotonic()-now,3),
        'windows':[{'span_us':x['span_us'],'hand_floor':x['metrics']['hand']['max_of_isolated_window_minimum_heads'],
                     'finger_floor':x['metrics']['finger']['max_of_isolated_window_minimum_heads']} for x in o['window_results']]}))
if __name__=='__main__':
    if sys.argv[1:]==['--scale']:scale()
    else:unittest.main(verbosity=2)
