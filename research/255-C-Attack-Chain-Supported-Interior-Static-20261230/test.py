import json,numpy as np
import chain as k
T=[]
def ck(n,v):assert v,n;T.append(n)
def evidence(times,separate=True):
 a=[dict(t=int(t),strength=2.,flux=.4,bands=4,rel=5.)for t in times];s=np.zeros((len(a),len(a)),bool)
 if separate:
  for i in range(len(a)-1):s[i,i+1]=True
 return a,s
# Four independent regular proposals, C missing one internal row.
t=np.array([100,160,220,280,340,800,840,880]);c=np.array([.8,.25,.8,.8,.18,.9,.7,.25]);a,s=evidence([100,160,220,280,800,840])
q=k.decide(t,c,a,s)
ck('one actual supported internal hole protected',q['added'].tolist()==[1]and q['selected'].tolist()==[True,True,True,True,False,True,True,False])
ck('no fabricated periodic continuation beyond chain stop',q['episodes'][0]['stop_extension_ms']==280 and not q['selected'][4])
ck('true quiet separate re-entry retained by C regardless uncertainty',q['selected'][5]and q['selected'][6])
ck('episode endpoints intact and all C unchanged',q['episodes'][0]['first_ms']==100 and q['episodes'][0]['last_ms']==280 and np.all(~q['base']|q['selected']))
# Irregular gaps no coherent interval relation: abstain.
t=np.array([100,130,240,300,340]);c=np.array([.8,.2,.8,.8,.8]);a,s=evidence(t);q=k.decide(t,c,a,s)
ck('irregular or mixed unconfirmed spacing does not force missing row',not len(q['added']) and np.array_equal(q['selected'],q['base']))
# One peak cannot support two competing adjacent candidates.
t=np.array([100,120,160,220,280]);c=np.array([.8,.2,.2,.8,.8]);a,s=evidence([100,160,220,280]);pair=k.assign(t,a);ck('one-to-one independent proposal cannot double count',len(pair)==4 and len({j for i,j in pair})==4)
# Genuine close independent sequence, no blanket cutoff60ms.
t=np.array([100,140,180,220]);c=np.array([.8,.18,.8,.8]);a,s=evidence(t);q=k.decide(t,c,a,s)
ck('all40ms independent attack intervals group without suppression',q['added'].tolist()==[1])
# Sustained or correlated response without positive separation cannot fill.
a,s=evidence(t,False);q=k.decide(t,c,a,s);ck('no separate attack evidence means abstain, not negative',not len(q['added'])and np.array_equal(q['base'],q['selected']))
# More than one internal omission or lack C endpoints => no automatic fill.
t=np.array([100,160,220,280,340,400]);c=np.array([.8,.2,.8,.2,.8,.8]);a,s=evidence(t);q=k.decide(t,c,a,s);ck('two holes never wholesale fill',not len(q['added']))
c=np.array([.2,.8,.2,.8,.8,.8]);q=k.decide(t,c,a,s);ck('unselected chain edge not filled from template',not len(q['added']))
# No valid evidence: C exact; absence not physical negative.
a,s=evidence([]);q=k.decide(t,c,a,s);ck('silence or absent support no C deletion/forced fill',q['no_C_deleted']and np.array_equal(q['selected'],q['base']))
# Strong isolated ending candidate outside supported episode retained as UNKNOWN;
# this narrow experiment cannot prove physical/author irrelevance.
t=np.array([100,160,220,280,340,1200]);c=np.array([.8,.2,.8,.8,.2,.5]);a,s=evidence([100,160,220,280]);q=k.decide(t,c,a,s)
ck('isolated original C tail only flagged UNKNOWN, not deleted',q['selected'][-1]and 5 in q['unknown_C_outside_supported'])
# Artificial nonmusic multiband step impulses on pure numeric mel grid:
# independent short attack proposals with gaps40ms.
m=np.full((150,80),-12.,np.float32)
for j in (20,24,28,32):
 m[j:j+1,:]=m[j:j+1,:]+3
a,s=k.acoustic_fronts(m);ck('numeric multi-band separated transient proposals form group',all(any(abs(x['t']-j*10)<=10 for x in a)for j in (20,24,28,32)))
t=np.array([200,240,280,320]);c=np.array([.8,.2,.8,.8]);q=k.decide(t,c,a,s);ck('actual support features and assignment protect 40ms interior',q['added'].tolist()==[1])
# Monotone decay with no independent renewed onset does not produce additions.
m=np.repeat(np.linspace(-5,-25,100)[:,None],80,axis=1);a,s=k.acoustic_fronts(m);ck('monotone decay no positive new attack proposals',len(a)==0)
# Sparse matching equals dense maximum cardinality then total distance on
# 100 nonmusical random time sets including ambiguous ties.
from scipy.optimize import linear_sum_assignment
rng=np.random.default_rng(255001)
for jj in range(100):
 ts=np.unique(rng.integers(0,1000,size=int(rng.integers(1,60))));aa=np.unique(rng.integers(0,1000,size=int(rng.integers(1,60))))
 A,_=evidence(aa);p0=k.assign(ts,A);D=abs(aa[:,None]-ts[None,:]);cost=np.full((len(aa),len(ts)+len(aa)),100000.);cost[:,:len(ts)]=np.where(D<=20,D,200000.)
 x,y=linear_sum_assignment(cost);p1=[(i,j)for i,j in zip(x,y)if j<len(ts)and D[i,j]<=20]
 assert len(p0)==len(p1) and sum(D[i,j]for i,j in p0)==sum(D[i,j]for i,j in p1)
ck('sparse exact one-to-one cardinality and minimum timing distance on 100 fixtures',True)
print(json.dumps(dict(passed=len(T),tests=T,numeric_only=True,no_actual_audio_or_author_data=True,no_training=True),indent=2))
