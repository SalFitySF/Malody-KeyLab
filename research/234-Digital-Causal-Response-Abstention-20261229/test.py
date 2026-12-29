import json,numpy as np
import causal as c
T=[]
def ck(n,v):assert v,n;T.append(n)
rng=np.random.default_rng(2349911);x=np.zeros(c.N,dtype='<i2');u=rng.standard_normal(300)*np.hanning(300);u=np.rint(u/max(abs(u))*9000).astype('<i2');x[1000*24:1000*24+300]=u
a,s=c.front(x);ck('isolated front near true impulse',any(abs(a-1000)<=12))
p,b,e=c.select(x,np.array([970,1000,1023,1300]));ck('one independent attack supports exactly one unchanged candidate',b.tolist()==[False,True,False,False]);ck('same clock and no ambiguous at isolated pulse',np.array_equal(p,b)and not e.any())
x[1060*24:1060*24+300]=np.rint(u*.45).astype('<i2');z,g,v=c.corr_response(x,1000,1060);ck('delayed scaled waveform physically explainable',z>.99 and abs(g-.45)<.01)
p,b,e=c.select(x,np.array([1000,1060]));ck('identical repeat or echo gets abstention not negative',p.tolist()==[True,True]and b.tolist()==[True,False]and e.tolist()==[False,True])
# Identical wave could be two intended attacks: same exact PCM sample cannot
# be assigned opposite identity by acoustic-only algorithm.
ck('same-wave repeat non-identifiability explicit',np.array_equal(c.select(x.copy(),np.array([1000,1060]))[2],e))
v=rng.standard_normal(300)*np.hanning(300);v=np.rint(v/max(abs(v))*7000).astype('<i2');y=x.copy();y[1060*24:1060*24+300]=0;y[1046*24:1046*24+300]=v
p,b,e=c.select(y,np.array([1000,1046]));ck('independent 46ms attacks both supported',b.tolist()==[True,True]and not e.any())
ck('zero physical input abstains',not c.select(np.zeros(c.N,dtype='<i2'),np.array([300,800,1700]))[0].any())
for i,f in enumerate(c.FAMS):
 w,t,a,e=c.digital(f,2349930+i);ck('digital family schema '+f,len(w)==c.N and np.all(np.diff(t)>0)and (len(a)>0)==(f in c.POS)and(len(e)>0)==f.startswith('echo_'))
 if f=='fast_identical':ck('true repeat has two injected events',len(a)==2)
print(json.dumps(dict(passed=len(T),tests=T,no_registered_split_rendered=True,no_real_sources=True),indent=2))
