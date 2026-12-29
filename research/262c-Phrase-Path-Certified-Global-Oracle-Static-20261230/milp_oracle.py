"""Static exact/certified sparse global MILP on synthetic clocks only.
No source inputs, author arrays, inference, plan export or actual scoring entry."""
from bisect import bisect_left,bisect_right
from fractions import Fraction as F
from collections import defaultdict
import math
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix
TOL=20; NEAR=70; INTEGER_TOL=1e-6
def need(v,m):
 if not v:raise ValueError(m)
def ints(a,strict=True):
 a=tuple(a);need(all(type(x)is int for x in a),'strict nonbool integer')
 if strict:need(all(x<y for x,y in zip(a,a[1:])),'strict order, no duplicates')
 return a
def rational(x):
 need(type(x) in (int,F),'exact rational input only, nonbool');return F(x)
def beat_windows(red,duration,beats=4):
 need(type(beats)is int and beats>0,'positive integer analysis beats')
 red=tuple((rational(a),rational(b))for a,b in red);end=rational(duration)
 need(red and red[0][0]==0 and end>0 and all(p>0 for a,p in red) and all(a<b for (a,p),(b,q)in zip(red,red[1:])) and all(0<=a<end for a,p in red),'strict actual tempo metadata, no inferred clock')
 e=[F(0)];cur=F(0);left=F(beats);i=0
 while cur<end:
  nxt=min(end,red[i+1][0]if i+1<len(red)else end);av=(nxt-cur)/red[i][1]
  if av>=left:
   cur+=left*red[i][1];e.append(cur);left=F(beats)
   if cur==nxt and cur<end:i+=1
  else:
   left-=av;cur=nxt
   if cur<end:i+=1
 if e[-1]!=end:e.append(end)
 return tuple(e)
def certificate(status,value,dual):
 """Numerical solver dual certificate: absent/inconsistent never proves.
  Returned integer lower bound is for minimization only."""
 if dual is None or not np.isfinite(dual):return False,None
 if value is not None and float(dual)>value+1e-5:return False,None
 lb=math.ceil(float(dual)-1e-5)
 if value is not None and lb>value:return False,None
 return bool(status==0 and value is not None and lb==value),lb
class B:
 def __init__(self):self.n=0;self.rows=[];self.lo=[];self.hi=[]
 def v(self):k=self.n;self.n+=1;return k
 def row(self,a,l=-np.inf,h=np.inf):
  a=tuple((i,int(v))for i,v in a.items()if v!=0);self.rows.append(a);self.lo.append(l);self.hi.append(h)
 def eq(self,a,k):self.row(a,k,k)
 def unit(self,a):return {i:1 for i in a}
 def solve(self,obj,timeout):
  # sparse exact integer coefficients; all vars binary, verified on incumbent
  I=[];J=[];D=[]
  for k,r in enumerate(self.rows):
   for i,v in r:I.append(k);J.append(i);D.append(v)
  A=coo_matrix((np.asarray(D,float),(I,J)),shape=(len(self.rows),self.n)).tocsc()
  c=np.zeros(self.n)
  for i,v in obj.items():c[i]=v
  q=milp(c,integrality=np.ones(self.n),bounds=Bounds(0,1),constraints=LinearConstraint(A,np.array(self.lo),np.array(self.hi)),options={'time_limit':float(timeout),'mip_rel_gap':0.,'presolve':True})
  sol=None;value=None
  if q.x is not None:
   z=np.rint(q.x).astype(int)
   need(np.max(abs(q.x-z),initial=0)<INTEGER_TOL and np.all((z>=0)&(z<=1)),'integer incumbent')
   for r,l,h in zip(self.rows,self.lo,self.hi):
    v=sum(z[i]*w for i,w in r);need(l<=v<=h,'incumbent constraint verified in exact integers')
   sol=z;value=sum(int(z[i])*v for i,v in obj.items())
  dual=getattr(q,'mip_dual_bound',None)
  proved,lb=certificate(int(q.status),value,dual)
  return dict(proved=proved,status=int(q.status),solution=sol,value=value,objective_lower_bound=lb)
def make(t,ref,base,edges,paths,mode,mandatory=(),budget=None,eq=True,force_base=False):
 t=ints(t);ref=ints(ref);base=ints(base);mandatory=ints(mandatory)
 edges=tuple(rational(x)for x in edges)
 need(len(edges)>1 and edges[0]==0 and all(a<b for a,b in zip(edges,edges[1:]))and all(0<=x<edges[-1] for x in t+ref),'strict audio-relative clock boundaries')
 need(all(0<=i<len(t)for i in base)and set(mandatory)<=set(base),'original C identities')
 need(type(mode)is int and mode in (1,2,3),'arm')
 if budget is None:budget=len(base)
 need(type(budget)is int and len(mandatory)<=budget<=len(t),'legal shared count')
 if mode==1:need(budget<=len(base),'near slots cannot add budget')
 b=B();X=[b.v()for _ in t]
 b.row(b.unit(X),budget if eq else 0,budget)
 for i in mandatory:b.eq({X[i]:1},1)
 if force_base:
  for i,x in enumerate(X):b.eq({x:1},int(i in set(base)))
 if mode==1:
  per_slot=defaultdict(list)
  for i,x in enumerate(X):
   z=[]
   for k in range(bisect_left(tuple(t[k]for k in base),t[i]-NEAR),bisect_right(tuple(t[k]for k in base),t[i]+NEAR)):
    q=b.v();z.append(q);per_slot[k].append(q)
   a=b.unit(z);a[x]=-1;b.eq(a,0)
  for zz in per_slot.values():b.row(b.unit(zz),h=1)
 elif mode==3:
  win=[tuple(range(bisect_left(t,a),bisect_left(t,c)))for a,c in zip(edges,edges[1:])]
  need(len(paths)==len(win),'frozen pure path library per window')
  for w,pp in zip(win,paths):
   W=set(w);lib=set()
   for q in pp:
    q=ints(q);need(set(q)<=W,'strict path membership in assigned half-open window');lib.add(q)
   lib|={tuple(i for i in base if i in W),()}
   pp=sorted(lib);z=[b.v()for q in pp];b.eq(b.unit(z),1)
   for i in w:
    d={v:1 for q,v in zip(pp,z)if i in q};d[X[i]]=-1;b.eq(d,0)
 # Sparse possible matches within physical tolerance, global across every boundary.
 Y={};byi=defaultdict(list);byj=defaultdict(list)
 for i,a in enumerate(t):
  for j in range(bisect_left(ref,a-TOL),bisect_right(ref,a+TOL)):
   v=b.v();Y[i,j]=v;byi[i].append((j,v));byj[j].append((i,v))
  d={v:1 for j,v in byi[i]};d[X[i]]=-1;b.row(d,h=0)
 for vv in byj.values():b.row({v:1 for i,v in vv},h=1)
 # Explicit crossing elimination; same-row/ref already unique.
 for (i,j),v in Y.items():
  for ii in range(i+1,bisect_right(t,ref[j]+TOL)):
   for jj,w in byi[ii]:
    if jj<j:b.row({v:1,w:1},h=1)
 # Complete contiguous rapid pair: relative spacing and selected adjacency, not merely endpoints.
 P={};by_start=defaultdict(list)
 for j in range(len(ref)-1):
  g=ref[j+1]-ref[j]
  if not 30<=g<=120:continue
  for i,y in byj[j]:
   for k,z in byj[j+1]:
    if i>=k or abs(t[k]-t[i]-g)>20:continue
    v=b.v();P[i,j,k]=v;by_start[k,j+1]
    b.row({v:1,y:-1},h=0);b.row({v:1,z:-1},h=0)
    between=X[i+1:k]
    if between:
     d=b.unit(between);d[v]=len(between);b.row(d,h=len(between))
    # v forced 1 iff both endpoints assigned and no selected between.
    d={v:1,y:-1,z:-1};d.update({a:1 for a in between});b.row(d,l=-1)
    by_start[i,j].append((k,v))
 Q=[]
 for (i,j,k),v in P.items():
  for l,w in by_start[k,j+1]:
   q=b.v();Q.append(q);b.row({q:1,v:-1},h=0);b.row({q:1,w:-1},h=0);b.row({q:1,v:-1,w:-1},l=-1)
 return b,X,Y,P,Q
def longest(ref,miss,fastonly=False):
 best=(0,0);start=None;last=None
 for j,x in enumerate(ref):
  if j not in miss:start=None;last=None;continue
  if start is None or (fastonly and last is not None and not 30<=x-ref[last]<=120):start=j
  last=j;best=max(best,(j-start+1,x-ref[start]))
 return dict(rows=int(best[0]),span_ms=int(best[1]))
def metrics(t,ref,X,Y,P,Q,z,base_ref=None):
 hits={j for (i,j),v in Y.items()if z[v]};selected=int(sum(z[i]for i in X));n=len(ref);p=len(hits)
 miss=set(range(n))-hits
 d=dict(hits=p,selected=selected,ref=n,F20=2*p/max(1,n+selected),precision=p/max(1,selected),recall=p/max(1,n),misselected=selected-p,triples=int(sum(z[i]for i in Q)),pairs=int(sum(z[i]for i in P.values())),abs_error=int(sum(abs(t[i]-ref[j])*z[v]for (i,j),v in Y.items())),longest_missed=longest(ref,miss),longest_missed_rapid=longest(ref,miss,True))
 if base_ref is not None:d.update(original_matched_ref_lost=len(set(base_ref)-hits),new_ref_matched=len(hits-set(base_ref)),retention_tie_caveat='one chosen lex optimum; not guaranteed min/max loss')
 return d,hits
def run(t,ref,base,edges,paths,mode,mandatory=(),budget=None,timeout=10,force_base=False,base_ref=None,reach_budget=False):
 """Fixed budget four lex passes. If timeout stop with certified primary interval
 (and stage-specific bounds). reach_budget maximizes hits with relaxed count then
 minimizes selected. Output only aggregate; returned baseline reference set is
 internal math for synthetic test. No actual source access path."""
 if reach_budget:budget=len(t)
 if budget is None:budget=len(base)
 b,X,Y,P,Q=make(t,ref,base,edges,paths,mode,mandatory,budget,not reach_budget,force_base)
 ob=[('hits',{v:-1 for v in Y.values()})]
 if reach_budget:ob+=[('min_count',{v:1 for v in X})]
 else:ob += [('triples',{v:-1 for v in Q}),('pairs',{v:-1 for v in P.values()}),('distance',{v:abs(t[i]-ref[j])for(i,j),v in Y.items()})]
 if base_ref is not None and not reach_budget:ob.append(('retention_tiebreak',{v:-1 for(i,j),v in Y.items()if j in base_ref}))
 stages=[];last=None;hitlo=0;hithi=min(len(t),len(ref),budget)
 for name,obj in ob:
  q=b.solve(obj,timeout);value=q['value'];bound=q['objective_lower_bound'];z=q['solution']
  stages.append(dict(objective=name,proved=q['proved'],status=q['status'],incumbent_min=value,certified_min_lower=bound))
  if z is not None:last=z
  if name=='hits':
   if value is not None:hitlo=-value
   if bound is not None and -bound>=hitlo:hithi=min(hithi,-bound)
   if q['proved']:hithi=hitlo
   need(hitlo<=hithi,'consistent primary hit interval')
  if not q['proved']:break
  b.eq(obj,value)
 best=None;hitset=None
 if last is not None:best,hitset=metrics(t,ref,X,Y,P,Q,last,base_ref)
 return dict(all_objectives_proved=len(stages)==len(ob)and all(q['proved']for q in stages),primary_hits_lower=hitlo,primary_hits_upper=hithi,budget=budget,metrics=best,stages=stages,variables=b.n,constraints=len(b.rows)),hitset
def solve_three(t,ref,base,edges,paths,mandatory=(),timeout=10):
 baseline,h=run(t,ref,base,edges,paths,2,mandatory,timeout=timeout,force_base=True)
 need(baseline['all_objectives_proved'],'baseline not certified')
 arms={str(m):run(t,ref,base,edges,paths,m,mandatory,timeout=timeout,base_ref=h)[0]for m in (1,2,3)}
 reach={str(m):run(t,ref,base,edges,paths,m,mandatory,timeout=timeout,reach_budget=True)[0]for m in (2,3)}
 for k,q in reach.items():
  if q['all_objectives_proved'] and arms[k]['all_objectives_proved']:
   q['additional_heads_to_reach_own_max']=max(0,q['metrics']['selected']-len(base));q['reachable_hits_gap_at_C_count']=q['metrics']['hits']-arms[k]['metrics']['hits']
  else:q['additional_heads_to_reach_own_max']=None
 return dict(baseline=baseline,arms=arms,reach_diagnostic=reach,scope='synthetic static only, no output choices')