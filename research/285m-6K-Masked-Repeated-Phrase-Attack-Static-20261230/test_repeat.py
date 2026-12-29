import numpy as np
import repeat_math as q

def a(x):return np.array(x,np.int64)
# Synthetic pure feature windows; no audio. Constant redline preserves actual sample clock.
n=24*10000;mel=np.zeros((n//240+1,80),np.float32);rng=np.random.default_rng(28501);pattern=rng.normal(size=(50,80)).astype(np.float32)
for i in range(len(mel)):mel[i]=pattern[i%50]
# 4 beats at 250ms =100frames, repeating context. Mask excludes query neighborhood.
w,v=q.windows([('0','250')],n,mel);assert len(w)==10 and v.shape==(10,32,8)
m=q.similarity(v,12);v2=v.copy();v2[:,8:17,:]+=10000;assert np.array_equal(m,q.similarity(v2,12))
a0=np.arange(0,n,2400,dtype=np.int64);b=np.arange(1140,n,2400,dtype=np.int64);d=b[::2];c=np.ones((n+59)//60,np.float32)*.5;p=np.union1d(b,d);st=np.where(np.isin(p,d),1,0).astype(np.int8)
z,s=q.build(a0,b,d,p,st,c,mel,[('0','250')],n,'synthetic');assert s['context_pairs']>0;assert s['common_budget']==3;assert all(len(z[k])==3 and np.all(q.nearest(a0,z[k])>960) and np.all(np.diff(z[k])>960)for k in 'LRS');assert all(set(z[k])<=set(b)for k in 'LRS')
# No similarity support: abstain, all arms identical; no invented events.
z2,s2=q.build(a0,b,d,p,st,c,np.zeros_like(mel),[('0','250')],n,'synthetic');assert s2['context_pairs']==0 and np.array_equal(z2['L'],z2['R'])and np.array_equal(z2['L'],z2['S'])
# Exact >40ms gate and no region overlap. Boundary nearest.
assert q.nearest(a([0,3000]),a([480,481,960,961,2000])).tolist()==[480,481,960,961,1000]
# Tempo boundary does not carry incomplete phrase; negative redline first window alignment.
w,_=q.windows([('-250','250'),('2250','300')],n,mel);assert all(st>=0 and (end:=st+4*bt)<=n and(not(st<2250*24<end)) for st,bt in w)
print('synthetic repeat contracts 8')
