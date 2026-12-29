"""Elementary manual contracts independent of the frozen test panel; no model."""
import numpy as np
import mechanism as m

def tests():
 n=57600;t=24000;cl=0
 def ck(x):
  nonlocal cl
  if not x:raise ValueError('mechanism manual contract '+str(cl+1))
  cl+=1
 def impulse(at,level=1.):
  x=np.zeros(n,np.int16);v=np.array([11000,-6000,11000,8000,-11000,-5500,10000,5200,-8600,10000,-3200,6750],np.float64);x[at:at+len(v)]=np.rint(v*level).astype(np.int16);return x
 # RMS is inclusive right-aligned (only known samples); there is no future-dependent window.
 z=np.zeros(15);z[7]=6;en=m.rms(z,3);ck(np.all(en[:7]==0)and abs(float(en[7])-6/np.sqrt(3))<1e-10 and en[10]==0)
 a=impulse(t+30*24);b=impulse(t+45*24);S,E=m.evidence(a/32768.);S2,E2=m.evidence(b/32768.);cut=t+30*24;ck(np.array_equal(S[:,:cut],S2[:,:cut])and np.array_equal(E[:,:,:cut],E2[:,:,:cut]))
 q=m.physical(a,t,None,None);ck(q['reason']=='physical_unique_offer'and q['proposed_sample']==t+30*24 and q['first_raw_detection_relative']>=q['front_relative_sample'])
 q2=m.physical(b,t,None,None);ck(q2['reason']=='physical_unique_offer'and q2['proposed_sample']==t+45*24 and q2['proposed_sample']-q['proposed_sample']==15*24)
 # Future cutoff physically strict, not an RMS-only prior loophole.
 c=a.copy();c[t+m.HALF-1]=110;ck(m.physical(c,t,None,None)['reason']=='current_or_history_has_independent_edge')
 ck(m.physical(impulse(t+15*24),t,None,None)['proposed_sample']is None)
 ck(m.physical(impulse(t+56*24),t,None,None)['proposed_sample']is None)
 ck(m.physical(a,t,t-80*24,None)['reason']=='old_candidate_neighbor')
 ck(m.physical(a,t,None,t+90*24)['reason']=='old_candidate_neighbor')
 d=a+impulse(t+95*24,.5);ck(m.physical(d,t,None,None)['proposed_sample']is None)
 d=a+impulse(t+170*24,.4);ck(m.physical(d,t,None,None)['proposed_sample']is None)
 d=a+impulse(t-130*24,.4);ck(m.physical(d,t,None,None)['proposed_sample']is None)
 ck(m.physical(impulse(t+30*24,.025),t,None,None)['proposed_sample']is None)
 s=np.zeros(n,np.int16);ck(m.physical(s,t,None,None)['proposed_sample']is None)
 # A sustained deterministic broadband-sign block is ambiguous, not a unique compact attack.
 rng=np.random.default_rng(777);s[t+30*24:t+95*24]=rng.integers(-10000,10001,65*24,dtype=np.int16);ck(m.physical(s,t,None,None)['proposed_sample']is None)
 ck(m.physical(a,100,None,None)['reason']=='missing_full_context')
 # Both surrogate futures have identical original prefix through sample t+511.
 low=a.copy();low[t-240*24:t-200*24]=np.arange(40*24)%51-25;z,r=m.surrogate_pair(low,t);ck(np.array_equal(z[:t+m.HALF],low[:t+m.HALF])and np.array_equal(r[:t+m.HALF],low[:t+m.HALF])and not z[t+m.HALF:].any()and np.array_equal(r[t+m.HALF:t+m.HALF+40*24],low[t-240*24:t-200*24]))
 ck(m.counter_ok(.8,[.32,.36],[0.,0.],[0.,0.]))
 ck(not m.counter_ok(.8,[.32,.46],[0.,0.],[0.,0.]))
 ck(not m.counter_ok(.56,[.43,.44],[0.,0.],[0.,0.]))
 ck(not m.counter_ok(.8,[.32,.36],[0.,1e-5],[0.,0.]))
 ck(not m.counter_ok(.8,[.32,.36],[0.,0.],[0.,1e-5]))
 ck(np.array_equal(m.apply_locked([1000,1800],[1100,1800],5000),[1000,1800]))
 ck(np.array_equal(m.apply_locked([1000,1800],[1000,1900],5000),[1000,1900]))
 ck(np.array_equal(m.apply_locked([],[],5000),[]))
 return {'mechanism_manual_contracts':cl}
if __name__=='__main__':print(tests())
