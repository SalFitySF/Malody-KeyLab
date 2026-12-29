import numpy as np,json
import relation as r
T=[]
def ck(n,v):assert v,n;T.append(n)
for f in r.FAMILIES:
 a,b,tm=r.sample(f,1000);x,y=r.features(a,tm),r.features(b,tm);ck(f+' same candidate clock and exact pair second energy',x['gap_ms']==y['gap_ms'] and abs(r.rms(r.local(a,tm[1]))-r.rms(r.local(b,tm[1])))<1e-9 and all(np.isfinite(list(x.values())))and all(np.isfinite(list(y.values()))))
a,b,t=r.sample('exact_repeat_echo',1000);ck('identical observation despite opposite causal construction labels',np.array_equal(a,b)and r.features(a,t)==r.features(b,t))
for f in r.FAMILIES:
 a,b,t=r.sample(f,1001);x=r.features(a,t);y=r.features(np.pad(a,(777,0))*1.7,[i+777 for i in t]);ck(f+' global level offset invariance',max(abs(x[v]-y[v])for v in r.FEATURES)<1e-5)
ck('paired identical metrics have chance dominance',r.compare([1,2,3],[1,2,3])['paired_high']==.5 and r.compare([1,2,3],[1,2,3])['auc']==.5)
print(json.dumps(dict(passed=len(T),tests=T,manual_seed_ids=[1000,1001],no_actual_schedule_rendered=True,no_music=True),indent=2))