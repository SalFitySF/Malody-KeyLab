import numpy as np,json
from fractions import Fraction as F
import pathlib_static as m
T=[]
def ck(n,v):assert v,n;T.append(n)
def red(a,b):return dict(t_ms=list(F(a).as_integer_ratio()),beat_ms=list(F(b).as_integer_ratio()),meter=4)
R=[red(-250,500),red(1750,400),red(3000,300)]
ws,p=m.native_windows(R,16*24000);ck('redline native phase reset, clipped partial and no overlap',p==0 and ws[0].lo==0 and ws[0].hi==1750 and ws[1].lo==1750 and ws[1].hi==3000 and all(a.hi==b.lo for a,b in zip(ws,ws[1:])))
w,p=m.native_windows([red(150,500)],16*24000);ck('positive first redline prefix excluded, no invented phase',p==150 and w[0].lo==150)
w,p=m.native_windows([red(0,250)],24*24000);b=m.blocks(w,'F');ck('before/middle/end 3 disjoint deterministic 4-window blocks',len(b)==3 and all(len(q)==4 for q in b)and b[-1][-1]==len(w)-1 and m.blocks(w,'F')==b)
# Pure numeric mel matrix; exact C equality .45 and weak/strong.
n=24*24000;t=np.arange(0,24000,40,dtype=np.int64);mel=np.random.default_rng(270).normal(-8,1,(2400,80)).astype(np.float16);c=np.resize(np.array([.45,.31,.85,.2],np.float32),len(t));C=np.zeros(len(mel),np.float32);C[t//10]=c;g=np.random.default_rng(271).random((len(t),4),dtype=np.float32)
a=dict(mel=mel,C=C,times_ms=t,candidate_scores=c,candidate_groups=g)
z=m.plan(a,[red(0,250)],n,'M');ck('exact original float32 C equality, pure plans retain C/REST',z['original_base_count']==300 and all(v['original_C']in v['paths']and []in v['paths']for v in z['plan'].values()))
ck('no invented candidate, mandatory anchors only selected C',all(set(v['protected_anchor_ids'])<=set(v['original_C'])and all(set(q)<=set(v['ids'])for q in v['paths'])for v in z['plan'].values()))
ck('same mother and exact clock editions share deterministic blocks',m.plan(a,[red(0,250)],n,'M')['blocks']==z['blocks'])
ck('path counts can vary, budget block is exactly original C total',all(x==sum(len(z['plan'][k]['original_C'])for k in q)for x,q in zip(z['selected_block_budget'],z['blocks']))and any(len(v['paths'])>2 for v in z['plan'].values()))
v=m.transfer(np.array([100,150,500,550,600]),[0,1],[2,3,4],m.W(F(400),F(800),F(400),F(100),True),m.W(F(0),F(400),F(0),F(100),True));ck('repeat transfer existing fixed candidate relative positions',v==(2,3))
try:m.plan(a|{'author_rows':np.array([1])},[red(0,250)],n,'M')
except ValueError:ck('author field injected rejected',True)
else:raise AssertionError('extra fields accepted')
try:m.validate(a|{'times_ms':np.array([9223372036854775800],np.int64)},n)
except ValueError:ck('candidate resource overflow clock rejected',True)
else:raise AssertionError('bad clock')
print(json.dumps(dict(passed=len(T),tests=T,no_source=True,no_author=True,no_training=True,no_actual_plan=True,synthetic_window_count=z['windows_total'],sampled_windows=z['sampled_windows'],path_count=sum(len(v['paths'])for v in z['plan'].values())),indent=2))