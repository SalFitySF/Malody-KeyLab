import json,random
from fractions import Fraction as F
from oracle import *
T=[];examples={}
def ck(n,v):assert v,n;T.append(n)
def run(name,t,ref,b,e,p,mandatory=(),equal=True):
 a=[oracle(t,ref,b,e,p,m,mandatory,equal)for m in (1,2,3)]
 ck(name+' O1/O3 subset O2',a[1]['F20']>=max(a[0]['F20'],a[2]['F20']))
 examples[name]=a;return a
# 4-beat window clock remains exact across redline.
ck('rational tempo change without reset',beat_windows(((0,500),(750,250)),2750)==(F(0),F(1375),F(2375),F(2750)))
ck('half-open boundary single candidate ownership',windows_for((100,500,600),(F(0),F(500),F(1000)))==((0,),(1,2)))
a=run('zero opportunity',(100,160,220),(100,160,220),(0,1,2),(0,500),(((0,1,2),),))
ck('all three exact equal',all(v['F20']==1 for v in a))
a=run('cross-window redistribution',(100,160,220,500,560,620),(500,560,620),(0,1,2),(0,400,800),(((0,1,2),),((3,4,5),)))
ck('whole path gains exact upper bound',a[0]['hits']==0 and a[1]['hits']==a[2]['hits']==3 and a[2]['triples']==1)
a=run('unhelpful whole-path library',(100,160,220,500,560,620),(500,560,620),(0,1,2),(0,400,800),(((0,1,2),),((3,4),)))
ck('unsupported path cannot pretend O2 gain',a[1]['hits']==3 and a[2]['hits']==0)
a=run('mandatory protected C anchor',(100,160,220,500,560,620),(500,560,620),(0,1,2),(0,400,800),(((0,),(0,1,2)),((3,4),(3,4,5))),mandatory=(0,))
ck('same protection lowers open upper bound',a[0]['hits']==0 and a[1]['hits']==a[2]['hits']==2)
a=run('natural budget can rest',(100,160,220,500,560,620),(500,560),(0,1,2),(0,400,800),(((0,1,2),),((3,4),(3,4,5))),equal=False)
ck('natural amount not fixed count',a[1]['selected']==a[2]['selected']==2 and a[1]['F20']==a[2]['F20']==1)
a=run('cross-boundary global matching',(460,490,510,540),(499,),(0,2),(0,500,1000),(((0,),(1,)),((2,),(3,))))
ck('one reference cannot be counted twice by windows',all(v['hits']==1 for v in a))
s=matching_stats((0,1,2,3),(100,140,160,220),(100,160,220))
ck('intervening unmatched row breaks complete chain',s['hits']==3 and s['pairs']==1 and s['triples']==0)
s=matching_stats((0,1,2),(100,140,180),(100,140,180))
ck('genuine 40ms fast triple retained',s['triples']==1 and s['pairs']==2)
ck('two selections cannot use same C slot',not fit_slots((0,1),(2,), (100,120,140)))
rng=random.Random(25920261230)
for j in range(60):
 t=tuple(sorted(rng.sample(range(10,490,10),rng.randint(3,8))));ref=tuple(sorted(rng.sample(range(10,490,10),rng.randint(1,6))));b=tuple(sorted(rng.sample(range(len(t)),rng.randint(1,len(t)))));e=(0,250,500)
 w=windows_for(t,e);p=tuple(tuple([(),tuple(v),tuple(v[::2])])for v in w)
 a=[oracle(t,ref,b,e,p,m,equal_budget=bool(j%2))for m in (1,2,3)]
 assert a[1]['F20']>=a[0]['F20'] and a[1]['F20']>=a[2]['F20']
ck('60 deterministic nested oracle fixtures pass',True)
print(json.dumps(dict(passed=len(T),tests=T,synthetic_examples=examples,no_source=True,no_author=True,no_training=True,no_inference=True),indent=2))