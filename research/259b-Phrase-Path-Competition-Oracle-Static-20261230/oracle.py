"""Tiny exact nonmusic integer-time mathematical oracle, static only.
No audio/author acquisition, inference, plan output or model modifications."""
from itertools import combinations,product
from fractions import Fraction as F
from functools import lru_cache
import math
TOL=20; NEAR=70
def need(v,m):
 if not v:raise ValueError(m)
def ordered_unique(x):
 x=tuple(x);need(all(isinstance(q,int) for q in x)and all(a<b for a,b in zip(x,x[1:])),'strict integer-ms unique clock');return x
def beat_windows(red,duration,beats=4):
 """Continuous beat integral across positive tempo nodes; no clock move.
 4-beat analysis sections, not guaranteed native bars/time signature."""
 red=tuple((F(a),F(b))for a,b in red);end=F(duration);need(red and red[0][0]==0 and end>0 and all(p>0 for a,p in red) and all(a<b for (a,p),(b,q) in zip(red,red[1:])) and all(a<end for a,p in red),'exact clock')
 edges=[F(0)];cur=F(0);left=F(beats);i=0
 while cur<end:
  nxt=min(end,red[i+1][0]if i+1<len(red)else end)
  dur=nxt-cur;avail=dur/red[i][1]
  if avail>=left:
   cur+=left*red[i][1];edges.append(cur);left=F(beats)
   if cur==nxt and cur<end:i+=1
  else:
   left-=avail;cur=nxt
   if cur<end:i+=1
 if edges[-1]!=end:edges.append(end)
 return tuple(edges)
def windows_for(t,edges):
 t=ordered_unique(t);edges=tuple(F(q)for q in edges)
 need(len(edges)>=2 and all(a<b for a,b in zip(edges,edges[1:])) and all(edges[0]<=q<edges[-1]for q in t),'valid half-open windows')
 return tuple(tuple(i for i,q in enumerate(t)if a<=q<b)for a,b in zip(edges,edges[1:]))
def fit_slots(sel,base,t):
 """Near replacement is monotone injection of selected indices into old C slots.
 Count may be <= old C; no reuse. Greedy earliest feasible slot is exact."""
 j=0
 for i in sel:
  a=t[i]
  while j<len(base) and t[base[j]]<a-NEAR:j+=1
  if j==len(base)or t[base[j]]>a+NEAR:return False
  j+=1
 return True
def matching_stats(sel,t,ref):
 """Exhaustive sparse ordered matching with lexicographic score.
 First maximal unique hits, then maximal complete adjacent rapid triplets/pairs,
 then min |error|. Consecutive chosen indices must be adjacent in the selection,
 not merely any two matched points. No reference or candidate reuse."""
 y=tuple(t[i]for i in sel);ref=ordered_unique(ref);n=len(y);m=len(ref)
 @lru_cache(None)
 def rec(i,j,pi,pj,run):
  best=(0,0,0,0)
  for a in range(i,n):
   for b in range(j,m):
    err=abs(y[a]-ref[b])
    if err>TOL:continue
    pair=bool(pi>=0 and a==pi+1 and b==pj+1 and 30<=ref[b]-ref[pj]<=120 and abs((y[a]-y[pi])-(ref[b]-ref[pj]))<=20)
    triple=bool(pair and run>=2)
    r=rec(a+1,b+1,a,b,min(2,run+1)if pair else 1)
    score=(1+r[0],int(triple)+r[1],int(pair)+r[2],-err+r[3])
    if score>best:best=score
  return best
 hit,tri,pair,e=rec(0,0,-1,-1,0);return dict(hits=hit,triples=tri,pairs=pair,abs_error=-e,selected=n,ref=m,F20=2*hit/max(1,n+m))
def oracle(t,ref,base,edges,paths,mode,mandatory=(),equal_budget=True):
 """O1 <= O2. O3 is subset of O2; pre-fixed full path library per window.
 All synthetic-only tiny fixtures; outputs aggregate metrics, not path IDs.
 Objective fixed count: lexicographic hits, triples, pairs, -abs error.
 <= budget: exact rational F20 first, then hits, triples, pairs, -error.
 O1 and O2 both inherit same budget and mandatory selected original anchors."""
 t=ordered_unique(t);ref=ordered_unique(ref);base=tuple(base);mandatory=set(mandatory)
 need(len(t)<=15,'tiny exhaustive oracle only')
 need(tuple(sorted(set(base)))==base and all(0<=i<len(t)for i in base)and mandatory<=set(base),'valid C budget/anchors')
 win=windows_for(t,edges);n=len(base);need(mode in (1,2,3),'three arms')
 if mode==3:
  need(len(paths)==len(win),'one path library per window')
  choices=[]
  for w,pp in zip(win,paths):
   w=set(w);lib={tuple(sorted(set(q)))for q in pp}
   need(all(set(q)<=w for q in lib),'path cannot cross its assigned window')
   # Fixed prior C path and REST included, but mandatory anchors apply globally.
   lib|={tuple(i for i in base if i in w),()}
   choices.append(sorted(lib))
  sels=(tuple(i for q in p for i in q)for p in product(*choices))
 else:
  sels=(s for k in (range(n+1)if not equal_budget else [n])for s in combinations(range(len(t)),k))
 best=None;feasible=0
 for s in sels:
  if len(s)>n or (equal_budget and len(s)!=n)or not mandatory<=set(s):continue
  if mode==1 and not fit_slots(s,base,t):continue
  feasible+=1;v=matching_stats(s,t,ref)
  val=(v['hits'],v['triples'],v['pairs'],-v['abs_error'])if equal_budget else(F(2*v['hits'],max(1,v['selected']+v['ref'])),v['hits'],v['triples'],v['pairs'],-v['abs_error'])
  if best is None or val>best[0]:best=(val,v)
 need(best is not None,'original C path must be feasible in every arm')
 return dict(best[1],feasible_choices=feasible,budget=n,equal_budget=equal_budget)