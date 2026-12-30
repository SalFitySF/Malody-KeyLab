"""Independent synthetic probability law checks; never opens model/data files."""
import collections
import copy
import itertools
import json
import math
import random
import subprocess
import sys
import time
import unittest
from pathlib import Path

import conditional_decoder as d

def logs(weights):
    return [None if x==0 else math.log(x) for x in weights]

def spec(mask,sub,lanes=None,hw=1):
    """Synthetic spec from small probability weights; lane map duration/weight pairs."""
    lanes=lanes or {}
    return {'mask':mask,'log_weight':logs([hw])[0],
            'ln_subsets':[{'mask':m,'log_weight':logs([w])[0]} for m,w in sub],
            'tails':[{'lane':l,'options':[{'duration':dur,'log_weight':logs([p])[0]} for dur,p in opts]}
                     for l,opts in sorted(lanes.items())]}

def q(heads,width=1,t=0,future=(50,),widths=(1,),duration=1000,previous=None):
    return dict(t=t,width=width,previous_ends=[None]*6 if previous is None else previous,
                future_times=list(future),future_widths=list(widths),duration=duration,head_specs=heads)

def prob(entries):
    a=[(k,0. if v is None else math.exp(v)) for k,v in entries]
    z=sum(v for _,v in a)
    return [(k,v/z) for k,v in a if v>0]

def legal(Q,act,only_next=False):
    ends=list(Q['previous_ends'])
    for l,du in act:
        if ends[l] is not None and ends[l]>=Q['t']:return False
        if not only_next and Q['t']+du>Q['duration']:return False
        ends[l]=Q['t']+du if du else None
    ts=Q['future_times'];ws=Q['future_widths']
    if only_next:
        ts=ts[:1];ws=[1]*len(ts)
    return all(sum(x is not None and x>=j for x in ends)+w<=6 for j,w in zip(ts,ws))

def raw_oracle(Q):
    """Direct probability product over each original support option (including
    duplicate durations); aggregate identical actions only after multiplying.
    No deadline, prefix-rank or DP calculation.
    """
    out=collections.defaultdict(float)
    hps=prob([(p['mask'],p['log_weight']) for p in Q['head_specs']])
    bymask={p['mask']:p for p in Q['head_specs']}
    for m,pm in hps:
        h=bymask[m]
        subsets=prob([(p['mask'],p['log_weight']) for p in h['ln_subsets']])
        tails={x['lane']:prob([(z['duration'],z['log_weight']) for z in x['options']])
               for x in h['tails']}
        for lm,plm in subsets:
            ls=[l for l in range(6) if lm&(1<<l)]
            for combo in itertools.product(*(tails[l] for l in ls)):
                props=math.prod(p for _,p in combo)
                durations=dict(zip(ls,[x for x,_ in combo]))
                a=tuple((l,durations.get(l,0)) for l in range(6) if m&(1<<l))
                out[m,lm,a]+=pm*plm*props
    return dict(out)

def accepted_oracle(Q):
    r=raw_oracle(Q);z={a:p for a,p in r.items() if legal(Q,a[2])}
    return z,sum(z.values())

def outcome(sample):
    return sample['head_mask'],sample['ln_mask'],tuple(tuple(a) for a in sample['action'])

def draw_prob(items,u):
    # Independent cumulative floating oracle on modest synthetic probabilities.
    total=sum(p for _,p in items)
    c=0
    for v,p in items:
        c+=p/total
        if u<c:return v
    return items[-1][0]

class Contract(unittest.TestCase):
    def compare(self,Q,seed=1):
        e,mass=accepted_oracle(Q)
        a=d.prepare(**Q)
        g=a.summary()
        if not mass:
            self.assertNotEqual(a.status,'OK')
            self.assertIsNone(g['log_feasible_mass'])
            self.assertIsNone(a.sample([.5]*14)['action'])
            return a,len(e)
        self.assertEqual(a.status,'OK')
        self.assertAlmostEqual(math.exp(g['log_feasible_mass']),mass,places=12)
        h=collections.defaultdict(float);s=collections.defaultdict(float)
        for (m,lm,_),v in e.items():h[m]+=v/mass;s[m,lm]+=v/mass
        gh={z['mask']:math.exp(z['log_probability']) for z in g['conditional_heads']}
        gs={(z['mask'],z['ln_mask']):math.exp(z['log_probability']) for z in g['conditional_head_ln']}
        self.assertEqual(set(gh),set(h));self.assertEqual(set(gs),set(s))
        for k,v in h.items():self.assertAlmostEqual(gh[k],v,places=12)
        for k,v in s.items():self.assertAlmostEqual(gs[k],v,places=12)
        rng=random.Random(seed)
        for _ in range(8):
            z=a.sample([rng.random() for i in range(14)])
            self.assertIn(outcome(z),e)
        return a,len(e)

    def test_full_chord_and_terminal(self):
        p=spec(63,[(63,1)],{l:[(49,.5),(50,.5)] for l in range(6)})
        Q=q([p],width=6,future=[50],widths=[3])
        a,n=self.compare(Q)
        self.assertAlmostEqual(math.exp(a.logmass),42/64)
        z=a.sample([.5]*14)
        self.assertEqual(z['head_mask'],63);self.assertEqual(z['ln_mask'],63)
        self.assertGreaterEqual(sum(v==49 for _,v in z['action']),3)
        # With terminal all-six LN and known physical end, long tails are valid.
        p=spec(63,[(63,1)],{l:[(47003,1)] for l in range(6)})
        Q=q([p],width=6,future=[],widths=[],duration=48000)
        a,n=self.compare(Q)
        self.assertEqual(a.sample([0]*14)['action'],[[l,47003] for l in range(6)])
        self.assertAlmostEqual(a.logmass,0.)
    def test_later_width_and_physical_end(self):
        p=spec(3,[(3,1)],{l:[(49,1),(119,1),(120,1),(200,1)] for l in (0,1)})
        Q=q([p],width=2,future=[50,120,220],widths=[1,5,2])
        a,n=self.compare(Q)
        self.assertAlmostEqual(math.exp(a.logmass),.75)
        # Note 119 is strictly earlier than future120; 120 blocks itself.
        for u in [.0,.5,.999999]:
            z=a.sample([u]*14);self.assertLessEqual(sum(v>=120 for _,v in z['action']),1)
        p=spec(1,[(1,1)],{0:[(20,.2),(21,.8)]})
        Q=q([p],t=100,width=1,future=[],widths=[],duration=120)
        a,n=self.compare(Q)
        self.assertAlmostEqual(math.exp(a.logmass),.2)
        self.assertEqual(a.sample([.9]*14)['action'],[[0,20]])
    def test_prefix_infeasibility(self):
        P=[100,100,100,100,None,None]
        p=spec(16,[(0,1)])
        Q=q([p],previous=P,future=[50],widths=[3])
        a,n=self.compare(Q)
        self.assertEqual(a.status,'PREFIX_INFEASIBLE')
        self.assertEqual(a.reason,'COMMITTED_FUTURE_WIDTH')
        A=q([],width=3,previous=P,future=[],widths=[])
        z=d.prepare(**A)
        self.assertEqual(z.reason,'COMMITTED_CURRENT_WIDTH')
        self.assertIsNone(z.sample([.5]*14)['action'])
    def test_joint_only_preapproved_head_masks(self):
        a=spec(1,[(1,1)],{0:[(50,1)]})
        b=spec(2,[(0,1)])
        Q=q([a,b],future=[50],widths=[6])
        obj,n=self.compare(Q)
        self.assertAlmostEqual(math.exp(obj.logmass),.5)
        self.assertEqual(obj.sample([.1]*14)['action'],[[1,0]])
        Q=q([a],future=[50],widths=[6])
        obj,n=self.compare(Q)
        self.assertEqual(obj.status,'ZERO_FEASIBLE_SUPPORT')
        self.assertEqual(obj.reason,'NO_MODEL_SUPPORT_FOR_ALLOWED_ACTIONS')
        self.assertIsNone(obj.sample([.1]*14)['action'])
    def test_rare_conditioned_support(self):
        p=spec(7,[(7,1)],{l:[(49,.01),(50,.99)] for l in range(3)})
        Q=q([p],width=3,future=[50],widths=[6])
        a,n=self.compare(Q)
        mass=math.exp(a.logmass);self.assertAlmostEqual(mass,1e-6,places=15)
        raw=raw_oracle(Q)
        first=[(k,v) for k,v in raw.items() if legal(Q,k[2],only_next=True)]
        # Direct E1-conditioned law for 61 single-next row (no end bound),
        # then legacy 64 independent retries against future width.
        per=mass/sum(v for _,v in first)
        chance=-math.expm1(64*math.log1p(-per))
        rng=random.Random(31031);success=0
        for trial in range(2000):
            for attempt in range(64):
                chosen=draw_prob(first,rng.random())
                if legal(Q,chosen[2]):
                    success+=1
                    break
        self.assertLessEqual(success,5)
        for _ in range(100):
            self.assertEqual(a.sample([rng.random() for j in range(14)])['action'],
                             [[0,49],[1,49],[2,49]])
        print(json.dumps({'rare_mass':mass,'legacy_64_acceptance_probability':chance,
                          'legacy_2000_successes':success,'exact_100_successes':100}),flush=True)
    def test_underflow_no_invented_support(self):
        p=dict(mask=1,log_weight=0,ln_subsets=[dict(mask=1,log_weight=0)],
               tails=[dict(lane=0,options=[dict(duration=49,log_weight=-1000),
                                           dict(duration=50,log_weight=0)])])
        Q=q([p],future=[50],widths=[6])
        a=d.prepare(**Q)
        self.assertEqual(a.status,'OK');self.assertAlmostEqual(a.logmass,-1000,places=10)
        self.assertEqual(a.sample([.7]*14)['action'],[[0,49]])
        # Log mass may exponentiate to zero in float64, but is finite and supported.
        self.assertEqual(math.exp(a.logmass),0.)
        p['tails'][0]['options'][0]['log_weight']=None
        obj=d.prepare(**Q)
        self.assertEqual(obj.status,'ZERO_FEASIBLE_SUPPORT')
    def test_probability_and_legacy_bridge(self):
        subset=[0.]*64;subset[0]=.25;subset[1]=.5;subset[3]=.25
        durations=[[10,49,50,50] for _ in range(6)]
        tails=[[.1,.2,.3,.4] for _ in range(6)]
        a=d.legacy_prob_spec(3,0,subset,tails,durations)
        b=spec(3,[(0,.25),(1,.5),(3,.25)],{l:list(zip(durations[l],tails[l])) for l in (0,1)})
        self.assertEqual(a,b)
        Q=q([a],width=2,future=[50],widths=[5])
        self.compare(Q)
        # Every allowed duration physically and geometrically feasible => condition identity.
        Q=q([a],width=2,future=[],widths=[],duration=200)
        c,n=self.compare(Q)
        self.assertAlmostEqual(c.logmass,0.)
    def test_empirical_tail_distribution_and_high_retry_baseline(self):
        # Nontrivial joint LN support, duplicate exact tails, two future constraints.
        p=spec(7,[(0,.12),(1,.2),(3,.33),(7,.35)],
               {0:[(19,.3),(49,.2),(90,.5)],
                1:[(19,.2),(49,.4),(90,.4)],
                2:[(19,.25),(49,.25),(49,.1),(90,.4)]})
        Q=q([p],width=3,future=[50,70],widths=[4,5])
        a,n=self.compare(Q)
        E,P=accepted_oracle(Q)
        raw=raw_oracle(Q);first=[(k,v) for k,v in raw.items() if legal(Q,k[2],only_next=True)]
        target={k:v/P for k,v in E.items()}
        for mode in ('exact','rejection'):
            rng=random.Random(310500 if mode=='exact' else 310501)
            counts=collections.Counter();N=10000
            for _ in range(N):
                if mode=='exact':
                    z=outcome(a.sample([rng.random() for j in range(14)]))
                else:
                    z=None
                    for __ in range(64):
                        c=draw_prob(first,rng.random())
                        if legal(Q,c[2]):z=c;break
                    if z is None:continue
                counts[z]+=1
            accepted=sum(counts.values())
            tv=.5*sum(abs(counts[k]/accepted-v) for k,v in target.items())
            self.assertGreater(accepted,.99*N);self.assertLess(tv,.035)
            print(json.dumps({'empirical':mode,'accepted':accepted,'tv_from_exact_oracle':tv,
                              'outcomes':len(target)}),flush=True)
    def test_seeded_exhaustive(self):
        rng=random.Random(310672);tested=0;supported=0;legal_count=0;prefix=0;zero=0
        for case in range(120):
            t=10;old=[None]*6
            for l in range(6):
                if rng.random()<.18:old[l]=rng.choice([20,45,80])
            free=[l for l in range(6) if old[l] is None or old[l]<t]
            if not free:continue
            width=rng.randint(1,min(4,len(free)))
            options=list(itertools.combinations(free,width));rng.shuffle(options)
            specs=[]
            for ls in options[:2]:
                m=sum(1<<l for l in ls)
                sub=[(z,rng.random() if rng.random()<.8 else 0) for z in range(64) if z&m==z]
                if not any(p for _,p in sub):sub[0]=(0,1)
                tails={}
                for lane in ls:
                    tails[lane]=[(rng.choice([4,19,20,29,30,44,45,69,70,100]),rng.random()+.01)
                                 for _ in range(rng.randint(1,3))]
                specs.append(spec(m,sub,tails,hw=rng.random()+.03))
            ft=sorted(rng.sample([25,30,40,55,80],rng.randint(0,3)))
            fw=[rng.randint(1,6) for _ in ft]
            Q=q(specs,width=width,t=t,future=ft,widths=fw,duration=rng.choice([90,100,160]),previous=old)
            a,n=self.compare(Q,seed=case)
            tested+=1;legal_count+=n
            supported+=a.status=='OK';prefix+=a.status=='PREFIX_INFEASIBLE';zero+=a.status=='ZERO_FEASIBLE_SUPPORT'
        self.assertEqual(tested,120)
        self.assertGreater(supported,0);self.assertGreater(prefix,0)
        print(json.dumps({'exhaustive_cases':tested,'positive_support_cases':supported,'prefix_failures':prefix,
                          'zero_support_cases':zero,'legal_outcomes':legal_count}),flush=True)
    def test_validation_cli_and_resource(self):
        Q=d.demo_request();frozen=copy.deepcopy(Q)
        self.assertEqual(d.request(Q),d.request(frozen));self.assertEqual(Q,frozen)
        bad=[]
        for action in ['future_dup','bad_width','tail_zero','nan_weight','bad_subset','invalid_mask','bad_uniform','bad_tail']:
            x=copy.deepcopy(Q)
            if action=='future_dup':x['future_times']=[50,50]
            elif action=='bad_width':x['future_widths'][0]=0
            elif action=='tail_zero':x['head_specs'][0]['tails'][0]['options'][0]['duration']=0
            elif action=='nan_weight':x['head_specs'][0]['log_weight']=float('nan')
            elif action=='bad_subset':x['head_specs'][0]['ln_subsets'][0]['mask']=64
            elif action=='invalid_mask':x['head_specs'][0]['mask']=62
            elif action=='bad_uniform':x['uniforms'][0]=1
            elif action=='bad_tail':x['head_specs'][0]['tails'].pop()
            bad.append(x)
        for x in bad:
            with self.assertRaises(d.Invalid):d.request(x)
        kw={k:v for k,v in Q.items() if k!='uniforms'}
        with self.assertRaises(d.ResourceLimit):d.prepare(**kw,work_limit=1)
        path=str(Path(d.__file__).resolve())
        for raw in ['{"foo":"do_not_echo"}','{"width":NaN}','{"x":'+'9'*6000+'}', '{"t":0,"t":1}']:
            r=subprocess.run([sys.executable,'-B',path,'--stdin'],input=raw,text=True,capture_output=True)
            self.assertEqual(r.returncode,2);self.assertEqual(json.loads(r.stdout),{'status':'INVALID_OR_RESOURCE_LIMIT'})

def scale():
    for N in (80,2000):
        for width in (3,6):
            heads=[]
            for ls in itertools.combinations(range(6),width):
                mask=sum(1<<l for l in ls)
                subset=[(lm,1.+(lm.bit_count()%3)) for lm in range(64) if lm&mask==lm]
                tails={l:[(19+31*i+(l%3),1.+((i+l)%5)) for i in range(40)] for l in ls}
                heads.append(spec(mask,subset,tails,hw=1.+mask%7))
            future=[20+40*i for i in range(N)]
            widths=[1+i%6 for i in range(N)]
            Q=q(heads,width=width,future=future,widths=widths,duration=future[-1]+2000)
            now=time.monotonic();p=d.prepare(**Q);a=p.sample([.4]*14)
            assert p.status=='OK' and a['status']=='OK'
            print(json.dumps({'future_rows':N,'width':width,'head_masks':len(heads),'tail_options':40,
                              'elapsed_s':round(time.monotonic()-now,3),'log_feasible_mass':p.logmass,
                              'joint_feasible_components':len(p.joint),'legal_sample':legal(Q,a['action'])}),flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['--scale']:scale()
    else:unittest.main(verbosity=2)
