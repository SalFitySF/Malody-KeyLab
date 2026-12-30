"""Supplementary synthetic-only coverage and scale receipts."""
import json
import random
import subprocess
import sys
import time
import unittest
from pathlib import Path

import phrase_join as m
from test_phrase_join import brute,tuple_label

def extra_exact():
    rng=random.Random(308042)
    comparisons=0;assignments=0
    for _ in range(80):
        t=0
        p=[]
        for i in range(8):
            rows=[]
            for j in range(rng.randint(1,3)):
                t+=rng.randint(20,160)
                rows.append({'t':t,'m':rng.randint(1,15)})
            p.append({'rows':rows,'mirrorable':True})
        T,H=rng.choice([65,80,100,130]),rng.choice([150,250,500])
        for preserve in (False,True):
            a=m.evaluate(p,T=T,H=H,max_reflections=8,preserve_left=preserve)
            b,n=brute(p,T,H,8,preserve)
            assert [tuple_label(z) for z in a['pareto']]==b
            if not preserve:assert n==256
            comparisons+=1;assignments+=n
    return {'comparisons':comparisons,'feasible_assignments':assignments}

def scale_phrases(n):
    t=0;P=[]
    masks=((1,2,4,8,8,4,2,1),(3,3,3,3,12,12,12,12),
           (1,4,2,8,2,4,1,8),(3,5,9,6,12,10,7,13))
    for i in range(n):
        if i%8==0:
            t+=1_000_000
        rows=[]
        for mask in masks[i%4]:
            t+=(45_000,65_000,85_000,125_000)[i%4]
            rows.append({'t':t,'m':mask})
        P.append({'rows':rows,'mirrorable':i%4!=0,'linked_to_previous':i>0 and i%13==0})
    return P

def scale():
    out=[]
    for n in (128,256):
        P=scale_phrases(n)
        for cap in (4,8):
            for preserv in (False,True):
                started=time.monotonic()
                item={'phrases':n,'rows':n*8,'cap':cap,'preserve_left':preserv}
                try:
                    a=m.evaluate(P,max_reflections=cap,preserve_left=preserv)
                    item.update(status='EXACT',pareto_labels=len(a['pareto']),baseline=a['baseline'],
                                greedy=a['greedy'],last_budget=a['componentwise_lower_envelope_not_joint'][-1])
                except m.ResourceLimit:
                    item['status']='RESOURCE_ABSTENTION'
                item['seconds']=round(time.monotonic()-started,3)
                out.append(item)
                print(json.dumps(item,sort_keys=True),flush=True)
    return out

class Supplement(unittest.TestCase):
    def test_duplicate_flags_and_nonfinite(self):
        path=str(Path(m.__file__).resolve())
        for txt in ['{"phrases":[],"phrases":[]}',
                    '{"phrases":[{"mirrorable":false,"mirrorable":true,"rows":[{"t":0,"m":1}]}]}',
                    '{"phrases":[],"H":NaN}','{"phrases":[],"H":Infinity}','{"phrases":[],"H":'+'9'*6000+'}']:
            run=subprocess.run([sys.executable,'-B',path,'--stdin'],input=txt,text=True,capture_output=True)
            self.assertEqual(run.returncode,2)
            self.assertEqual(json.loads(run.stdout),{'status':'INVALID_OR_RESOURCE_LIMIT'})
    def test_extra_exact(self):
        a=extra_exact()
        self.assertEqual(a['comparisons'],160)
        self.assertGreaterEqual(a['feasible_assignments'],80*257)
        print(json.dumps(a,sort_keys=True),flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['--scale']:
        scale()
    else:
        unittest.main(verbosity=2)
