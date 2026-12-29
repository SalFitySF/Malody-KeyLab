import json,random,sys,importlib.util
from pathlib import Path
from fractions import Fraction as F
import milp_oracle as m
old=Path(__file__).resolve().parent.parent/'259b-Phrase-Path-Competition-Oracle-Static-20261230'/'oracle.py'
s=importlib.util.spec_from_file_location('tiny_exact',old);v=importlib.util.module_from_spec(s);s.loader.exec_module(v)
T=[];out={}
def ck(n,x):assert x,n;T.append(n)
def rejects(f):
 try:f()
 except (ValueError,TypeError):return True
 return False
ck('reject zero beats and bool clock',rejects(lambda:m.beat_windows(((0,500),),1000,0))and rejects(lambda:m.beat_windows(((False,500),),1000))and rejects(lambda:m.ints([False,5])))
ck('exact tempo continuous integration and half-open boundary',m.beat_windows(((0,500),(750,250)),2750)==(F(0),F(1375),F(2375),F(2750)))
ck('clock out-of-bounds refs reject',rejects(lambda:m.make((100,),(500,),(0,),(0,500),(),2)))
ck('missing or nonfinite dual never proves',all(m.certificate(0,3,d)==(False,None)for d in (None,float('nan'),float('inf'))))
ck('inconsistent dual cannot invalidate primal interval',m.certificate(0,3,3.1)==(False,None)and m.certificate(1,-3,-2.9)==(False,None))
ck('finite integral-containing bound proves only on optimal solver status',m.certificate(0,-3,-3.2)==(True,-3)and m.certificate(1,-3,-3.2)==(False,-3)and m.certificate(0,-3,-4.2)==(False,-4))
rng=random.Random(26220261230)
for j in range(45):
 t=tuple(sorted(rng.sample(range(10,490,10),rng.randint(3,8))));ref=tuple(sorted(rng.sample(range(10,490,10),rng.randint(1,6))));base=tuple(sorted(rng.sample(range(len(t)),rng.randint(1,len(t)))));e=(0,250,500);w=v.windows_for(t,e);p=tuple(((),tuple(q),tuple(q[::2]))for q in w);mandatory=base[:1]if j%4==0 else ()
 for arm in (1,2,3):
  a=v.oracle(t,ref,base,e,p,arm,mandatory,True);z,_=m.run(t,ref,base,e,p,arm,mandatory)
  assert z['all_objectives_proved'] and z['primary_hits_lower']==z['primary_hits_upper']==a['hits'],(j,arm,z,a)
  assert all(z['metrics'][k]==a[k]for k in ('hits','triples','pairs','abs_error','selected')),(j,arm,z,a)
ck('135 exact fixed-budget MILP arms match independent tiny enumeration',True)
# Simple crossing with two nearby refs and boundary; no double count.
t=(460,490,510,540);ref=(499,);base=(0,2);e=(0,500,1000);p=(((0,),(1,)),((2,),(3,)))
a=m.solve_three(t,ref,base,e,p);ck('global near-window ref counted once',all(z['metrics']['hits']==1 for z in a['arms'].values()));out['boundary']=a
# More rows actually required for full candidate coverage.
t=(100,160,220,500,540,580,620,660);ref=(500,540,580,620,660);base=(0,1,2);e=(0,400,800);p=(((0,),(0,1,2)),((3,4,5),(3,4,5,6,7)))
a=m.solve_three(t,ref,base,e,p);ck('relaxed path capacity gap and exact min extra rows',a['arms']['2']['metrics']['hits']==3 and a['reach_diagnostic']['2']['additional_heads_to_reach_own_max']==2 and a['reach_diagnostic']['3']['additional_heads_to_reach_own_max']==2);out['budget_gap']=a
# No chosen candidate can bridge an intervening false action in rapid completeness.
z,_=m.run((100,140,160,220),(100,160,220),(0,1,2,3),(0,500),(),2,force_base=True);ck('contiguous fast structure not endpoints only',z['metrics']['triples']==0 and z['metrics']['pairs']==1)
# Across larger static artificial clocks, exact sparse MILP with many windows:
# deterministic 120 candidates, 10 windows; no music or source.
t=tuple(100+i*40 for i in range(120));ref=tuple(t[i] for i in range(120)if i%5!=0);base=tuple(i for i in range(120)if i%3!=0);e=tuple(range(0,5001,500));e=e if e[-1]>max(t)else e+(5500,);w=v.windows_for(t,e);p=tuple((tuple(q),tuple(i for i in q if i%5!=0),tuple(i for i in q if i%2==0))for q in w)
a=m.solve_three(t,ref,base,e,p,mandatory=base[:3],timeout=15);ck('large sparse certificate or honest bounds',all(z['primary_hits_lower']<=z['primary_hits_upper']for z in a['arms'].values())and all(z['metrics']['selected']==len(base)for z in a['arms'].values()if z['metrics']));out['120_candidates']=a
print(json.dumps(dict(passed=len(T),tests=T,examples=out,no_source=True,no_author=True,no_training=True,no_actual_score=True),indent=2,allow_nan=False))