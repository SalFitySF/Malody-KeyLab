"""Exact shared-path diagnostic optimizer for fixed one-option slots.
Works on numeric arrays. No files, music or author data input in this module.
"""
import itertools
import numpy as np
TOL=480;ENV=720

def need(ok,s):
 if not bool(ok):raise ValueError(s)

def clock(t):
 t=np.asarray(t);need(t.dtype==np.int64 and t.ndim==1 and np.all(t>=0)and np.all(np.diff(t)>0),'integer increasing clock');return t

def pair(c,r,tol=TOL,reverse=False):
 c,r=clock(c),clock(r);out=[]
 if reverse:
  i,j=len(c)-1,len(r)-1
  while i>=0 and j>=0:
   d=int(c[i])-int(r[j])
   if d>tol:i-=1
   elif d< -tol:j-=1
   else:out.append((i,j));i-=1;j-=1
  return tuple(reversed(out))
 i=j=0
 while i<len(c)and j<len(r):
  d=int(c[i])-int(r[j])
  if d< -tol:i+=1
  elif d>tol:j+=1
  else:out.append((i,j));i+=1;j+=1
 return tuple(out)

def components(t,rlist):
 t=clock(t);join=np.zeros(max(0,len(t)-1),bool);ranges=[]
 for r in rlist:
  r=clock(r);lo=np.searchsorted(r,t-ENV);hi=np.searchsorted(r,t+ENV,side='right');ranges.append((lo,hi))
  if len(t)>1:join|=lo[1:]<hi[:-1]
 cuts=np.r_[0,np.flatnonzero(~join)+1,len(t)] if len(t)else np.array([0],np.int64)
 return [(int(a),int(b),[(int(lo[a]),int(hi[b-1]))for lo,hi in ranges])for a,b in zip(cuts[:-1],cuts[1:])]

def validate(t,opts,n):
 t=clock(t);need(opts.dtype==np.int64 and opts.shape==(len(t),3)and np.array_equal(opts[:,1],t),'original slot retained')
 need(np.all(np.diff(t)>=720)and np.all(t<n),'physical slots')
 for j,sign in ((0,-1),(2,1)):
  ok=opts[:,j]>=0;v=opts[ok,j];d=(v-t[ok])*sign;need(np.all(v<n)and np.all((d>0)&(d<=240)),'bounded shift')

def better(candidate,old):
 # exactly max total matches; min movement; lexicographic earliest path; lex matches
 return old is None or (-candidate[0],candidate[1],candidate[2],candidate[3])<(-old[0],old[1],old[2],old[3])

def solve_component(t,opts,rs,mode,baseline,guard):
 n=len(t);K=len(rs);need(mode in (1,2,3)and K>0,'oracle mode');need(n<=4096,'component length cap')
 # Protected reference rows/pairs from exact original A path, per edition.
 oldslot=[dict(x)for x in baseline];oldref=[{j:i for i,j in x}for x in baseline]
 pr=[np.r_[0,np.cumsum(np.isin(np.arange(len(r)),list(oldref[k])),dtype=np.int64)]for k,r in enumerate(rs)]
 def skip(k,last,j):return mode==1 or int(pr[k][j])-int(pr[k][last+1])==0
 states={tuple([-1]*K):(0,0,(),tuple(()for _ in rs))};trans=0;maxstates=1
 for i in range(n):
  if i%64==0:guard()
  new={};xp=sorted(int(x)for x in opts[i]if x>=0)
  # References earlier than next slot envelope can no longer be matched.
  floors=[int(np.searchsorted(r,t[i+1]-ENV))-1 if i+1<n else len(r)-1 for r in rs]
  for last,rec in states.items():
   for x in xp:
    sets=[]
    for k,r in enumerate(rs):
     lo=int(np.searchsorted(r,x-TOL));hi=int(np.searchsorted(r,x+TOL,side='right'));choices=[]
     if mode!=3 or i not in oldslot[k]:choices.append(-1)
     for j in range(max(lo,last[k]+1),hi):
      if mode==3 and (i in oldslot[k] and oldslot[k][i]!=j or j in oldref[k] and oldref[k][j]!=i):continue
      if skip(k,last[k],j):choices.append(j)
     sets.append(choices)
    for js in itertools.product(*sets):
     trans+=1;need(trans<=2000000,'component transition cap')
     if trans%4096==0:guard()
     newlast=[];feasible=True;add=0;seq=[]
     for k,j in enumerate(js):
      prev=last[k];v=j if j>=0 else prev;f=max(v,floors[k])
      # Expired protected rows cannot be discarded; old pair constraints imply same.
      if mode>1 and int(pr[k][f+1])-int(pr[k][v+1])!=0:feasible=False;break
      newlast.append(f);add+=j>=0;seq.append(rec[3][k]+(((i,j),)if j>=0 else ()))
     if not feasible:continue
     key=tuple(newlast);candidate=(rec[0]+add,rec[1]+abs(x-int(t[i])),rec[2]+(x,),tuple(seq))
     if better(candidate,new.get(key)):
      new[key]=candidate;need(len(new)<=20000,'component state cap')
  need(new,'baseline feasible path lost');need(len(new)<=20000,'component state cap');maxstates=max(maxstates,len(new));states=new
 best=None
 for v in states.values():
  if better(v,best):best=v
 need(best is not None,'exact solution')
 return best,dict(transitions=trans,max_states=maxstates)

def solve(t,opts,rlist,n,mode,guard=lambda:None):
 t=clock(t);rlist=[clock(x)for x in rlist];validate(t,opts,n);need(all(not len(r)or r[-1]<n for r in rlist),'reference physical clock')
 baseline=[pair(t,r)for r in rlist];bslots=[np.array([i for i,j in z],np.int64)for z in baseline];path=np.empty(len(t),np.int64);allpairs=[[]for _ in rlist];stat=dict(components=0,max_component_slots=0,max_component_states=0,transitions=0,shift_cost=0,shifted_slots=0)
 # Envelope guarantees no shared reference edge crosses cuts; over-connected blocks may cost more, never alter optimum.
 for j,(a,b,rg) in enumerate(components(t,rlist)):
  if j%128==0:guard()
  rs=[r[l:h]for r,(l,h)in zip(rlist,rg)];bl=[tuple((i-a,j-l)for i,j in z[int(np.searchsorted(bs,a)):int(np.searchsorted(bs,b))])for z,bs,(l,h)in zip(baseline,bslots,rg)]
  for k,z in enumerate(bl):need(all(0<=j<len(rs[k])for i,j in z),'baseline component locality')
  if not any(len(r)for r in rs):
   path[a:b]=t[a:b];continue
  best,st=solve_component(t[a:b],opts[a:b],rs,mode,bl,guard);path[a:b]=best[2]
  for k,(l,h)in enumerate(rg):allpairs[k].extend((i+a,j+l)for i,j in best[3][k])
  stat['components']+=1;stat['max_component_slots']=max(stat['max_component_slots'],b-a);stat['max_component_states']=max(stat['max_component_states'],st['max_states']);stat['transitions']+=st['transitions'];stat['shift_cost']+=best[1]
  need(stat['transitions']<=50000000,'recording per arm/mode transition cap')
 stat['shifted_slots']=int((path!=t).sum());need(np.all(np.diff(path)>0)and np.all(np.abs(path-t)<=240)and np.all(np.any(opts==path[:,None],axis=1)),'legal shared slot path')
 for k,z in enumerate(allpairs):
  r=rlist[k];bs=set(baseline[k]);zs=set(z);need(len(z)==len(zs)and all(abs(int(path[i])-int(r[j]))<=TOL for i,j in z)and all(a<c and b<d for (a,b),(c,d)in zip(z[:-1],z[1:])),'ordered actual matching pairs')
  if mode==2:need({j for i,j in bs}<={j for i,j in zs},'O2 exact original hit preservation')
  if mode==3:need(bs<=zs,'O3 exact old pairing preservation')
  need(len(z)<=len(pair(path,r))<=len(pair(t,r,720)),'M20slot <= M30A')
  if mode==1:need(len(z)==len(pair(path,r)),'O1 equals ordinary max cardinality per edition')
 return path,[tuple(z)for z in allpairs],stat
