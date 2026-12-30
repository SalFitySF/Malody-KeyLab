"""Synthetic complete enumeration and negative controls for joint planning."""
import copy
import itertools
import json
import random
import subprocess
import sys
import time
import unittest
from pathlib import Path

import persistent_planner as p

def action(ident,lanes,d=0,cost=0,durs=None):
    return {'id':ident,'heads':[[l,d if durs is None else durs[i]] for i,l in enumerate(lanes)],'cost':cost}
def row(t,w,actions,preferred=None,locked=None):
    q={'t':t,'width':w,'actions':actions}
    if preferred is not None:q['preferred_id']=preferred
    if locked is not None:q['locked_id']=locked
    return q
def win(ident,lo,hi,lanes,mn=None,mx=None,relax=False):
    return {'id':ident,'start':lo,'end':hi,'lanes':lanes,'min_heads':mn,'max_heads':mx,'relaxable':relax}
def setup(keys,rows,windows,prefix=None,boundary=0,horizon=300,duration=1000,future=None,budget=0):
    state=p.boundary_from_prefix(keys=keys,duration=duration,boundary=boundary,windows=windows,
                                  prefix_rows=[] if prefix is None else prefix)
    return dict(keys=keys,duration=duration,horizon_end=horizon,state=state,rows=rows,
                windows=windows,external_future=[] if future is None else future,
                relaxation_budget=budget)
def split_lock_case(keys):
    side=keys//2
    left=(1<<side)-1;right=left<<side
    W=[win(0,90,110,left,mn=side,relax=True),
       win(1,190,210,right,mn=side,relax=True)]
    acts=[action(i,ls) for i,ls in enumerate(itertools.combinations(range(keys),side))]
    l_id=next(a['id'] for a in acts if [l for l,_ in a['heads']]==list(range(side)))
    r_id=next(a['id'] for a in acts if [l for l,_ in a['heads']]==list(range(side,keys)))
    R=[row(0,1,[action(0,[0],800),action(1,[side],800)],preferred=0),
       row(100,side,acts,preferred=l_id),row(200,side,acts,preferred=r_id)]
    return R,W

def oracle(Q,budget,relax):
    """Independent full Cartesian enumeration: no state merging, no incremental
    window closure, explicit occupancy, whole path final window counting."""
    opts=[]
    for r in Q['rows']:
        a=r['actions']
        if 'locked_id' in r:a=[x for x in a if x['id']==r['locked_id']]
        opts.append(a)
    valid=[];K=Q['keys']
    for path in itertools.product(*opts):
        committed=Q['state'];ends=list(committed['ends'])
        counts=list(committed['window_counts']);ok=True;cost=0;changed=0;ids=[]
        # Check every head against all releases, exactly as simple replay.
        per=[]
        for r,a in zip(Q['rows'],path):
            t=r['t'];ids.append(a['id']);cost+=a.get('cost',0)
            changed+=int('preferred_id' in r and a['id']!=r['preferred_id'])
            assert len(a['heads'])==r['width']
            if any(ends[l] is not None and ends[l]>=t for l,d in a['heads']):
                ok=False;break
            for l,d in a['heads']:
                if d:ends[l]=t+d
                else:ends[l]=None
                per.append((t,l))
        if not ok:continue
        if any(sum(e is not None and e>=r['t'] for e in ends)+r['width']>K
               for r in Q['external_future']):continue
        slack=0
        for i,w in enumerate(Q['windows']):
            count=counts[i]+sum(w['start']<=t<w['end'] and bool(w['lanes']&(1<<l)) for t,l in per)
            a=0 if w.get('min_heads') is None else max(0,w['min_heads']-count)
            b=0 if w.get('max_heads') is None else max(0,count-w['max_heads'])
            if a+b and not (relax and w.get('relaxable',False)):ok=False;break
            slack+=a+b
        if ok and slack<=budget:
            key=(slack,changed,cost,tuple(ids))
            valid.append(key)
    return min(valid) if valid else None,len(valid)
def label(out):
    w=out['witness']
    return (w['constraint_slack_units'],w['changed_preferred_rows'],w['proposal_cost'],tuple(w['action_ids']))

class Contract(unittest.TestCase):
    def compare(self,Q):
        x=p.plan(**Q)
        strict,n=oracle(Q,0,False)
        if strict is not None:
            self.assertTrue(x['original_command_met']);self.assertEqual(x['original']['status'],'EXACT')
            self.assertEqual(label(x['original']),strict);self.assertIsNone(x['replan_proposal'])
            return x,n,0
        self.assertFalse(x['original_command_met']);self.assertIsNone(x['original']['witness'])
        self.assertNotEqual(x['original']['status'],'RESOURCE_LIMIT')
        a=x['replan_proposal']
        if Q['relaxation_budget'] and any(w['relaxable'] for w in Q['windows']):
            alt,nalt=oracle(Q,Q['relaxation_budget'],True)
            if alt is not None:
                self.assertEqual(a['status'],'PROPOSAL_ONLY_EXACT')
                self.assertEqual(label(a),alt)
            else:
                self.assertTrue(a is None or a['witness'] is None)
            return x,n,nalt
        self.assertIsNone(a)
        return x,n,0

    def test_4k_6k_persistent_window_counterexample(self):
        for K in (4,6):
            R,W=split_lock_case(K)
            # Isolated windows each feasible even though same LN spans both.
            for w in W:
                x,_,_=self.compare(setup(K,R,[w]))
                self.assertTrue(x['original_command_met'])
            x,_,_=self.compare(setup(K,R,W,budget=1))
            self.assertFalse(x['original_command_met'])
            self.assertEqual(x['replan_proposal']['witness']['constraint_slack_units'],1)
            self.assertEqual(x['replan_proposal']['witness']['fixed_heads'],1+K)
            self.assertTrue(x['no_automatic_commit'])
            # Lock earlier lane on left, prohibit relaxing first left constraint.
            P=copy.deepcopy(R);V=copy.deepcopy(W);P[0]['locked_id']=0;V[0]['relaxable']=False
            a,_,_=self.compare(setup(K,P,V,budget=1))
            self.assertIsNone(a['replan_proposal']['witness'])
    def test_new_supported_short_tail_and_exact_release(self):
        for K in (4,6):
            R,W=split_lock_case(K);side=K//2
            R[0]['actions'].append(action(2,[side],200))
            a,_,_=self.compare(setup(K,R,W))
            self.assertFalse(a['original_command_met'])
            R[0]['actions'].append(action(3,[side],199))
            b,_,_=self.compare(setup(K,R,W))
            self.assertTrue(b['original_command_met']);self.assertEqual(b['original']['witness']['action_ids'][0],3)
    def test_prefix_counts_and_cross_horizon_tail(self):
        W=[win(7,0,150,3,mx=1)]
        R=[row(100,1,[action(0,[0]),action(1,[2])],preferred=0)]
        Q=setup(4,R,W,prefix=[{'t':20,'heads':[[0,0]]}],boundary=80,horizon=200)
        self.assertEqual(Q['state']['window_counts'],[1])
        a,_,_=self.compare(Q)
        self.assertEqual(a['original']['witness']['action_ids'],[1])
        self.assertEqual(a['original']['witness']['window_counts'][0]['head_count'],1)
        R=[row(150,1,[action(0,[0]),action(1,[1],400)],preferred=0)]
        Q=setup(4,R,[],prefix=[{'t':0,'heads':[[0,150]]}],boundary=100,horizon=200)
        self.assertEqual(Q['state']['ends'],[150,None,None,None])
        a,_,_=self.compare(Q)
        self.assertEqual(a['original']['witness']['action_ids'],[1])
        self.assertEqual(a['original']['witness']['carry'],{'boundary':200,'active_ends':[None,550,None,None]})
    def test_half_open_initial_gap_and_empty_rest_segment(self):
        W=[win(0,0,50,15,mn=1,mx=1),win(1,50,100,15,mn=1,mx=1),win(2,100,200,15,mx=1)]
        pre=[{'t':49,'heads':[[0,0]]}]
        R=[row(50,1,[action(0,[0])]),row(100,1,[action(0,[1])])]
        Q=setup(4,R,W,prefix=pre,boundary=50,horizon=200)
        a,_,_=self.compare(Q)
        self.assertEqual([w['head_count'] for w in a['original']['witness']['window_counts']],[1,1,1])
        y,_,_=self.compare(setup(4,[],[win(0,0,20,15,mn=1)],horizon=100))
        self.assertEqual(y['original']['status'],'COMMITTED_CONSTRAINT_CONFLICT')
        z,_,_=self.compare(setup(4,[],[win(0,0,20,15,mx=0)],horizon=100))
        self.assertEqual(z['original']['witness']['fixed_rows'],0)
    def test_full6_true_hard_configuration_external_width(self):
        # Six simultaneous LN; exactly one release prior to the outside segment width 1.
        long=action(0,range(6),durs=[49,150,150,150,150,150])
        r=[row(0,6,[long],preferred=0,locked=0)]
        q=setup(6,r,[],horizon=40,future=[{'t':50,'width':1}])
        a,_,_=self.compare(q)
        self.assertTrue(a['original_command_met'])
        self.assertEqual(a['original']['witness']['fixed_heads'],6)
        self.assertEqual(a['original']['witness']['carry']['active_ends'],[49,150,150,150,150,150])
        q['external_future']=[{'t':50,'width':6}]
        b,_,_=self.compare(q)
        self.assertEqual(b['original']['status'],'NO_EXTERNAL_WIDTH_COMPATIBLE_WITNESS')
        r[0].pop('locked_id')
        r[0]['actions'].append(action(1,range(6),d=49))
        c,_,_=self.compare(q)
        self.assertEqual(c['original']['witness']['action_ids'],[1])
    def test_width_intent_no_pooled_reweight(self):
        q=setup(6,[row(0,2,[action(0,[0,1]),action(1,[0])])],[])
        with self.assertRaises(p.Invalid):p.plan(**q)
        # Pooled 50/50 masses (1 vs .01) would distort the higher-width request.
        for width,weight in ((1,1.),(2,.01)):
            R=[row(0,width,[action(0,range(width),cost=int((1-weight)*1000))])]
            a,_,_=self.compare(setup(6,R,[]))
            self.assertEqual(a['original']['witness']['fixed_heads'],width)
        self.assertAlmostEqual(.5*.01/(.5*1+.5*.01),.0099009900990099)
        a,_,_=self.compare(setup(6,[row(0,2,[])],[]))
        self.assertEqual(a['original']['status'],'NO_JOINT_FIXED_WIDTH_WITNESS')
    def test_keep_preferred_and_explicit_slack_only(self):
        R=[row(0,1,[action(0,[0],cost=8),action(1,[2],cost=0)],preferred=0),
           row(100,1,[action(0,[0],cost=8),action(1,[2],cost=0)],preferred=0)]
        a,_,_=self.compare(setup(4,R,[]))
        self.assertEqual(a['original']['witness']['action_ids'],[0,0])
        for r in R:r['locked_id']=0
        W=[win(0,0,200,3,mx=1,relax=True)]
        b,_,_=self.compare(setup(4,R,W,budget=0))
        self.assertFalse(b['original_command_met']);self.assertIsNone(b['replan_proposal'])
        c,_,_=self.compare(setup(4,R,W,budget=1))
        self.assertFalse(c['original_command_met'])
        self.assertEqual(c['replan_proposal']['witness']['constraint_slack_units'],1)
        self.assertEqual(c['replan_proposal']['witness']['action_ids'],[0,0])
        self.assertEqual(c['replan_proposal']['witness']['fixed_heads'],2)
    def test_invalid_and_resource(self):
        q=p.demo_request();frozen=copy.deepcopy(q)
        self.assertEqual(p.request(q),p.request(frozen));self.assertEqual(q,frozen)
        for mode in ('mixed','lanes','id','duration','rowtime','stateids','negativecount','futurecount','windowend','futuretime','lock'):
            x=copy.deepcopy(q)
            if mode=='mixed':x['rows'][0]['width']=2
            elif mode=='lanes':x['rows'][0]['actions'][0]['heads'][0][0]=4
            elif mode=='id':x['rows'][0]['actions'][0]['id']=True
            elif mode=='duration':x['rows'][0]['actions'][0]['heads'][0][1]=1001
            elif mode=='rowtime':x['rows'][1]['t']=0
            elif mode=='stateids':x['state']['window_ids']=[False,True]
            elif mode=='negativecount':x['state']['window_counts'][0]=-1
            elif mode=='futurecount':x['state']['window_counts'][0]=1
            elif mode=='windowend':x['windows'][1]['end']=301
            elif mode=='futuretime':x['external_future']=[{'t':299,'width':1}]
            elif mode=='lock':x['rows'][0]['locked_id']=255
            with self.assertRaises(p.Invalid):p.request(x)
        a=p.plan(**q,state_limit=1)
        self.assertEqual(a['original']['status'],'RESOURCE_LIMIT')
        self.assertIsNone(a['original']['witness']);self.assertIsNone(a['replan_proposal'])
        b=p.plan(**q,work_limit=1)
        self.assertEqual(b['original']['status'],'RESOURCE_LIMIT')
        self.assertIsNone(b['replan_proposal'])
        with self.assertRaises(p.Invalid):
            p.boundary_from_prefix(keys=4,duration=300,boundary=100,windows=[],
                    prefix_rows=[{'t':0,'heads':[[0,50]]},{'t':50,'heads':[[0,0]]}])
        path=str(Path(p.__file__).resolve())
        for raw in ['{"keys":4,"keys":6}', '{"keys":NaN}', '{"keys":'+'9'*6000+'}', '{"private":"never_echo"}']:
            r=subprocess.run([sys.executable,'-B',path,'--stdin'],input=raw,text=True,capture_output=True)
            self.assertEqual(r.returncode,2);self.assertEqual(json.loads(r.stdout),{'status':'INVALID_OR_RESOURCE_LIMIT'})
    def test_seeded_exact_comparison(self):
        rng=random.Random(311031);count=0;strictN=0;altN=0;strict_feas=0;alt_feas=0
        for case in range(240):
            K=4 if case%2==0 else 6;n=rng.randint(1,4);horizon=250
            prefix=[{'t':0,'heads':[[rng.randrange(K),rng.choice([0,30,120])]]}]
            W=[]
            for j in range(rng.randint(0,4)):
                lo=rng.choice([0,40,70,100,150]);hi=rng.choice([x for x in [50,100,150,200,250] if x>lo])
                mask=rng.randint(1,(1<<K)-1)
                a,b=sorted([rng.randint(0,7),rng.randint(0,7)])
                W.append(win(j,lo,hi,mask,mn=a if rng.random()<.7 else None,mx=b,relax=rng.random()<.6))
            R=[]
            for i in range(n):
                width=rng.randint(1,K);opts=[]
                for ident in range(rng.randint(1,4)):
                    ls=rng.sample(range(K),width)
                    opts.append(action(ident,ls,cost=rng.randint(0,5),
                                        durs=[rng.choice([0,0,20,50,100,200]) for l in ls]))
                R.append(row(50+50*i,width,opts,preferred=rng.choice(opts)['id'],
                             locked=rng.choice(opts)['id'] if rng.random()<.18 else None))
            F=[{'t':t,'width':rng.randint(1,K)} for t in (270,350) if rng.random()<.6]
            Q=setup(K,R,W,prefix=prefix,boundary=40,horizon=horizon,duration=500,future=F,budget=rng.randint(0,4))
            a,n0,n1=self.compare(Q);strictN+=n0;altN+=n1
            strict_feas+=a['original_command_met'];alt_feas+=a['replan_proposal'] is not None and a['replan_proposal']['witness'] is not None
            count+=1
        self.assertEqual(count,240);self.assertGreater(strict_feas,0);self.assertGreater(alt_feas,0)
        print(json.dumps({'exact_comparisons':count,'strict_feasible_cases':strict_feas,'alternate_feasible_cases':alt_feas,
                          'strict_feasible_assignments':strictN,'alternate_feasible_assignments':altN}),flush=True)

def scale():
    for n in (16,32,64):
        K=6;R=[];pref=[]
        for i in range(n):
            width=(i%6)+1;t=50+i*80
            a=[(i+j)%6 for j in range(width)]
            b=[(x+3)%6 for x in a]
            c=[(x+1)%6 for x in a]
            acts=[action(0,a),action(1,b,cost=1),action(2,c,cost=2,durs=[120 if j==0 else 0 for j in range(width)])]
            R.append(row(t,width,acts,preferred=0,locked=0 if i%7==0 else None));pref.extend((t,l) for l in a)
        horizon=50+n*80
        W=[]
        for i in range(0,n,4):
            lo=50+i*80;hi=min(horizon,lo+5*80);mask=7 if i%8==0 else 56
            v=sum(lo<=t<hi and mask&(1<<l)!=0 for t,l in pref)
            W.append(win(i,lo,hi,mask,mn=max(0,v-1),mx=v+1))
        Q=setup(K,R,W,horizon=horizon,duration=horizon+1000,future=[{'t':horizon+100,'width':6}])
        now=time.monotonic();o=p.plan(**Q);status=o['original']['status']
        if status=='EXACT':
            assert o['original']['witness']['changed_preferred_rows']==0
            assert o['original']['witness']['fixed_heads']==sum(r['width'] for r in R)
        else:assert status=='RESOURCE_LIMIT'
        print(json.dumps({'rows':n,'windows':len(W),'status':status,'elapsed_s':round(time.monotonic()-now,3),
                          'preferred_kept':status=='EXACT'}),flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['--scale']:scale()
    else:unittest.main(verbosity=2)
