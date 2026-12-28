"""41: known-onset clock features and grid-relative release model. Strictly 81 previous fit groups, 3 fixed CV folds."""
from pathlib import Path
import sys,os,ctypes,math,time,random,json,hashlib,subprocess,bisect
from collections import Counter,defaultdict
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;CV=ROOT/'37-6K-GPU-Grouped-Feedback-CV-20261228';PREV=ROOT/'32-6K-GPU-Joint-Decoder-Pilot-20261228'
sys.path.insert(0,str(PREV));import run_pilot as old
from run_pilot import seq,DEV
from model import State,COL
import validate_sequence as ev
SEED=411228;K=16;NABS=6;NREL=40;NG=8;BS=seq.BS;CORE=seq.CORE;BURN=seq.BURN
RB=np.array([.125,.25,.5,1.,2.,4.,8.],np.float32)
LOGLO=np.log1p(np.r_[0.,RB]);LOGHI=np.log1p(np.r_[RB,math.expm1(8.)])
def log(s,**q):seq.log(s,**q)
def write(name,obj):
 p=HERE/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');t.replace(p)
def health():
 b=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,temperature.gpu','--format=csv,noheader,nounits'],text=True,creationflags=0x08000000).strip().splitlines()[0]
 mem,tmp=map(float,b.split(','));log('gpu_health',free_MiB=mem,temp_C=tmp)
 if mem<1100 or tmp>=85 or time.monotonic()-T0>900:raise KeyboardInterrupt('GPU reserve/temperature/time budget')
def stop():
 global LAST
 if time.monotonic()-LAST>9:health();LAST=time.monotonic()
 return (HERE/'STOP').exists()
def clock_arrays(times,bp):
 t=np.asarray(times,np.int32);beat=np.asarray(bp,np.float32)
 assert len(t)>0 and np.all(t[1:]>t[:-1]) and (beat>0).all()
 anchors=np.zeros((len(t),K),np.int32)
 for k in range(1,K+1):
  if k<len(t):anchors[:-k,k-1]=t[k:]-t[:-k]
 f=np.zeros((len(t),NG),np.float32)
 for u,k in enumerate((1,2,4)):
  x=anchors[:,k-1];f[:,2*u]=np.where(x>0,x/(x+200.+(k-1)*100.),0.);f[:,2*u+1]=x>0
 for u,ms in enumerate((500,1000),6):
  n=np.searchsorted(t,t+ms,side='right')-np.arange(len(t))-1;f[:,u]=np.minimum(n/32.,1.)
 return anchors,f,beat
def rel_target(n,anch,beat):
 """All positive integer-ms targets recoverable; no snapping. Each before/at next candidate is distinct.
 Past 16-anchor cutoff, classify positive remainder in beat units and regress its log duration.
 """
 nnz=int((anch>0).sum());i=int(np.searchsorted(anch[:nnz],n,side='left'))
 if i<nnz:
  a=int(anch[i]);pr=int(anch[i-1]) if i else 0
  if a==n:return 2*i+1,0.
  assert pr<n<a
  return 2*i,(n-pr)/(a-pr)
 mx=int(anch.max());extra=n-mx;assert extra>0
 v=extra/beat;z=int(np.searchsorted(RB,v,side='right'))
 return 2*K+z,float(math.log1p(v))
def rel_legal(A):
 # Tensor shape (...,16): exact supported if positive, strict interval needs at least 1 integer inside.
 prev=torch.cat((torch.zeros_like(A[...,:1]),A[...,:-1]),-1)
 pair=torch.stack(( (A-prev)>1,A>0),-1).flatten(-2)
 return torch.cat((pair,torch.ones((*A.shape[:-1],8),dtype=torch.bool,device=A.device)),-1)
def relative_support(A,B,values):
 # numpy (...,6,40), A (...,16), B (...); return durations per lane/classes.
 shape=values.shape;A=A.astype(np.int64);P=np.concatenate([np.zeros_like(A[...,:1]),A[...,:-1]],-1)
 g=values[...,0:32:2];g=np.clip(g,-50,50);frac=1./(1.+np.exp(-g))
 before=P[...,None,:]+np.rint(frac*(A-P)[...,None,:]);before=np.maximum(P[...,None,:]+1,np.minimum(A[...,None,:]-1,before))
 exact=np.broadcast_to(A[...,None,:],before.shape)
 log_extra=np.logaddexp(0.,values[...,32:]);q=np.clip(log_extra,LOGLO,LOGHI)
 extra=np.maximum(1,np.rint(np.expm1(q)*B[...,None,None]));past=A.max(-1)[...,None,None]+extra
 ds=np.empty(shape,np.int64);ds[...,0:32:2]=np.maximum(1,before).astype(np.int64);ds[...,1:32:2]=np.maximum(1,exact);ds[...,32:]=past.astype(np.int64)
 return ds
def decode_target(c,res,A,b):
 # Exact reconstruction for testing true arbitrary tails; before fraction and fallback log normalization.
 if c<32:
  i=c//2;prev=int(A[i-1]) if i else 0;t=int(A[i])
  return t if c%2 else prev+int(round(res*(t-prev)))
 return int(A.max())+max(1,int(round(math.expm1(res)*b)))
def prep(x):
 g,key,rows,a=seq.prep(x);t=[r[0] for r in rows];B=[r[1][0] for r in rows];A,features,beats=clock_arrays(t,B)
 cls=np.zeros_like(a['bin']);res=np.zeros(a['dur'].shape,np.float32)
 for i,c in zip(*np.where(a['dur']>0)):
  n=int(a['dur'][i,c]);j,v=rel_target(n,A[i],float(beats[i]));cls[i,c]=j;res[i,c]=v
  assert abs(decode_target(j,v,A[i],float(beats[i]))-n)<=1
 a.update(grid=features,anchors=A,beat=beats,rclass=cls,rres=res)
 return g,key,rows,a
class Net(nn.Module):
 def __init__(self,arm):
  super().__init__();self.arm=arm;self.nc=NREL if arm=='relative' else NABS
  self.emb=nn.Embedding(64,20);self.inp=nn.Sequential(nn.Linear(60+seq.NF+NG,80),nn.LayerNorm(80),nn.SiLU())
  self.gru=nn.GRU(80,seq.H,batch_first=True);self.out=nn.Sequential(nn.Linear(seq.H+80,128),nn.LayerNorm(128),nn.SiLU())
  self.lane=nn.Linear(128,63);self.hd=nn.Sequential(nn.Linear(148,96),nn.SiLU(),nn.Linear(96,6*(1+self.nc*(2 if arm=='relative' else 1))))
  self.register_buffer('cols',torch.arange(1,64,dtype=torch.long))
 def enc(self,ids,f,grid,h=None):
  if self.arm=='absolute':grid=torch.zeros_like(grid)
  z=self.inp(torch.cat((self.emb(ids).flatten(-2),f,grid),-1));r,h=self.gru(z,h);return self.out(torch.cat((r,z),-1)),h
 def lane_logits(self,o,occ):
  return self.lane(o).masked_fill((self.cols&occ.unsqueeze(-1))!=0,-10000.)
 def heads(self,o,m,A):
  v=self.hd(torch.cat((o,self.emb(m)),-1)).unflatten(-1,(6,-1));h=v[...,0];d=v[...,1:1+self.nc]
  if self.arm=='relative':return h,d.masked_fill(~rel_legal(A).unsqueeze(-2),-10000.),v[...,1+self.nc:]
  return h,d,None
def minibatch(data,inds):
 n=len(inds);L=BURN+CORE
 shapes={'id':(3,),'f':(seq.NF,),'grid':(NG,),'anchors':(K,),'beat':(),'occ':(),'m':(),'dur':(6,),'bin':(6,),'rclass':(6,),'rres':(6,)}
 arr={k:np.zeros((n,L)+sh,np.float32 if k in ('f','grid','beat','rres') else np.int64) for k,sh in shapes.items()}
 arr['m'][:]=1;core=np.zeros((n,L),np.bool_)
 for j,(idx,s) in enumerate(inds):
  raw=data[idx][3];a=max(0,s-BURN);b=min(len(raw['m']),s+CORE);l=b-a
  for k in arr:arr[k][j,:l]=raw[k][a:b]
  core[j,s-a:l]=True
 out={k:torch.from_numpy(v).to(DEV) for k,v in arr.items()};out['core']=torch.from_numpy(core).to(DEV);return out
def loss(net,bt):
 o,_=net.enc(bt['id'],bt['f'],bt['grid']);m=bt['m'];h,d,r=net.heads(o,m,bt['anchors']);c=bt['core'];mt=net.lane_logits(o,bt['occ'])
 lm=(m.unsqueeze(-1)&(1<<torch.arange(6,device=DEV)))!=0;cm=lm&c.unsqueeze(-1);y=bt['dur']>0;dm=cm&y
 l=F.cross_entropy(mt[c],m[c]-1);h=F.binary_cross_entropy_with_logits(h[cm],y[cm].float())
 if dm.any():
  cls=(bt['rclass'] if net.arm=='relative' else bt['bin'])[dm]
  dur=F.cross_entropy(d[dm],cls)
  if net.arm=='relative':
   v=r[dm].gather(-1,cls.unsqueeze(-1)).squeeze(-1)
   between=(cls<32)&(cls%2==0);fallback=cls>=32
   p=torch.where(between,v.sigmoid(),F.softplus(v));ok=between|fallback
   residual=F.smooth_l1_loss(p[ok],bt['rres'][dm][ok]) if ok.any() else v.sum()*0.
  else:residual=dur*0.
 else:dur=d.sum()*0.;residual=dur
 return l+.48*h+.25*dur+.15*residual,(l,h,dur,residual)
def save(net,j,arm,e,steps,reps):
 f=HERE/f'f{j}-{arm}.pt';tmp=f.with_suffix('.tmp');torch.save({'schema':'6k-grid-tail-pilot-1','fold':j,'arm':arm,'epoch':e,'steps':steps,'abs_reps':reps,'state':{k:v.detach().cpu().clone() for k,v in net.state_dict().items()}},tmp);tmp.replace(f)
def train(fit,j,arm,reps):
 # Identical shared layers initialized in same order; equal seeds and teacher update budget.
 torch.manual_seed(SEED+j);torch.cuda.manual_seed_all(SEED+j);net=Net(arm).to(DEV)
 rng=random.Random(SEED+j);idx=seq.chunks(fit);opt=torch.optim.AdamW(net.parameters(),lr=.0017,weight_decay=.004)
 hist=[];steps=0;t0=time.monotonic()
 for e in range(1,13):
  net.train();rng.shuffle(idx);q=np.zeros(4);n=0
  for g in opt.param_groups:g['lr']=.00035+.00135*.5*(1+math.cos(math.pi*(e-1)/11))
  for i in range(0,len(idx),BS):
   bt=minibatch(fit,idx[i:i+BS]);L,v=loss(net,bt);opt.zero_grad(set_to_none=True);L.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.5);opt.step();q+=np.array([float(x.detach()) for x in v]);n+=1;steps+=1
  assert np.isfinite(q).all()
  save(net,j,arm,e,steps,reps);k={'epoch':e,'steps':steps,'seconds':round(time.monotonic()-t0,2),'mean_batch_nats_lane_LN_duration_resid':(q/n).tolist()};hist.append(k)
  write(f'f{j}-{arm}-train.json',hist)
  if e in (1,4,8,12):log('epoch_done',fold=j,arm=arm,**k);health()
  if stop():raise KeyboardInterrupt('STOP')
 return net.eval()
def durations(net,a,b,r,reps):
 if net.arm=='relative':return relative_support(a,b,r)
 return np.broadcast_to(np.array(reps,np.int64),(*a.shape[:-1],6,6))
def expected_median(p,ds):
 ix=np.argsort(ds,axis=-1);v=np.take_along_axis(p,ix,axis=-1);dd=np.take_along_axis(ds,ix,axis=-1)
 k=np.minimum(np.sum(np.cumsum(v,axis=-1)<.5,axis=-1),p.shape[-1]-1)
 return np.take_along_axis(dd,k[...,None],axis=-1)[...,0]
@torch.no_grad()
def teacher(net,data,reps):
 gs=defaultdict(Counter)
 for i,(g,key,rows,a) in enumerate(data):
  kk=gs[g];hid=None
  for start in range(0,len(rows),384):
   z=slice(start,start+384);ids=ev.T(a['id'][z],DEV,torch.long)[None];f=ev.T(a['f'][z],DEV)[None];grid=ev.T(a['grid'][z],DEV)[None];A=ev.T(a['anchors'][z],DEV,torch.long)[None];m=ev.T(a['m'][z],DEV,torch.long)[None];occ=ev.T(a['occ'][z],DEV,torch.long)[None];dur=ev.T(a['dur'][z],DEV,torch.long)[None]
   lm=ev.T(seq.LMASK[a['m'][z]],DEV)[None];y=dur>0
   o,hid=net.enc(ids,f,grid,hid);v=net.lane_logits(o,occ);p=F.log_softmax(v,-1);h,d,r=net.heads(o,m,A)
   kk['rows']+=m.numel();kk['lane_nll']+=float((-p.gather(-1,(m-1)[...,None])).sum())/math.log(2);kk['top1']+=int((v.argmax(-1)==m-1).sum())
   kk['heads']+=int(lm.sum());kk['ln_nll']+=float(F.binary_cross_entropy_with_logits(h[lm],y[lm].float(),reduction='sum'))/math.log(2);kk['LN']+=int(y.sum())
   hp=h.sigmoid();pr=hp>=.5;kk['tp']+=int((pr&y&lm).sum());kk['fp']+=int((pr&~y&lm).sum());kk['fn']+=int((~pr&y&lm).sum())
   if y.any():
    probs=d[0].softmax(-1).cpu().numpy();ds=durations(net,a['anchors'][z],a['beat'][z],r[0].cpu().numpy() if r is not None else None,reps)
    med=expected_median(probs,ds);actual=a['dur'][z];zln=actual>0;kk['tail_mae']+=float(np.abs(med[zln]-actual[zln]).sum())
    a1=a['anchors'][z,:1];known=(a1>0)&zln
    kk['ln_next']+=int(known.sum());kk['next_state_diff']+=int(((med>a1)!=(actual>a1))[known].sum())
    # conditional predicted occupancy probability given actual LN, only where next clock exists
    pred_occ_prob=(probs*(ds>a1[:,:,None])).sum(-1)
    kk['next_brier']+=float(((pred_occ_prob-(actual>a1).astype(float))**2)[known].sum())
  if i%12==0 and stop():raise KeyboardInterrupt('STOP')
 def rat(x,y):return float(x/y) if y else None
 per={g:{'lane_bits':rat(k['lane_nll'],k['rows']),'top1':rat(k['top1'],k['rows']),'LN_bits':rat(k['ln_nll'],k['heads']),'tail_mae_ms':rat(k['tail_mae'],k['LN']),
         'hold_F1':rat(2*k['tp'],2*k['tp']+k['fp']+k['fn']) if k['LN'] else None,
         'true_LN_next_occupancy_mismatch':rat(k['next_state_diff'],k['ln_next']),'true_LN_next_occupancy_brier':rat(k['next_brier'],k['ln_next']),
         'rows':k['rows'],'heads':k['heads'],'LN':k['LN'],'LN_next':k['ln_next']} for g,k in gs.items()}
 return per
def draw(w,rng):return old.safe_draw(w,rng)
def joint_lane(st,t,nxt,cols,weights,ds,rng):
 # Product distribution over each lane's positive predicted candidate times plus tap.
 # A conditioned draw prevents all-lane blockage; no later modification of any selected duration.
 if nxt is None or any(c not in cols and st.ends[c]<=nxt for c in range(6)):
  return [(c,int(d[draw(w,rng)])) for c,w,d in zip(cols,weights,ds)],False
 safe=ds<=nxt-t;assert safe[:,0].all();p=np.sum(weights*safe,axis=-1)/np.sum(weights,axis=-1)
 first=[];q=1.
 for prob in p:
  prob=max(0.,min(1.,float(prob)));first.append(q*prob);q*=1-prob
 j=draw(first,rng);ns=[]
 for i,(c,w,d) in enumerate(zip(cols,weights,ds)):
  a=w.copy()
  if i<j:a[safe[i]]=0
  elif i==j:a[~safe[i]]=0
  ns.append((c,int(d[draw(a,rng)])))
 return ns,True
def make_grid(data,jitter=False):
 out=[]
 for g,key,rows,a in data:
  times=np.array([r[0] for r in rows],dtype=np.int64);bp=[r[1] for r in rows]
  if jitter:
   rng=np.random.default_rng(int(key[:16],16)^0x1741);x=times.copy();n=len(x)
   # Independent bounded integer clock perturbation, preserve order; same perturbed clock for each model.
   for i in range(n):
    lo=max(-8,int(times[i-1]-times[i]+1)//2) if i else -8
    hi=min(8,int(times[i+1]-times[i]-1)//2) if i+1<n else 8
    x[i]+=int(rng.integers(min(lo,0),max(hi,0)+1))
   assert np.all(x[1:]>x[:-1]);times=x
  A,F,B=clock_arrays(times,[q[0] for q in bp]);out.append((times,bp,A,F,B))
 return out
@torch.no_grad()
def rollout(net,data,reps,label,jitter=False):
 gs=make_grid(data,jitter);n=len(gs);ss=[State() for _ in gs];p=[old.Extra() for _ in gs]
 for x in p:x.reset()
 hid=torch.zeros((1,n,seq.H),device=DEV);randoms=[random.Random(int(x[1][:16],16)^671926) for x in data];ct=Counter()
 N=max(len(z[0]) for z in gs)
 for i in range(N):
  act=[j for j,x in enumerate(gs) if i<len(x[0])];aa=ev.T(act,DEV,torch.long)
  fs=[seq.feat(ss[j],int(gs[j][0][i]),gs[j][1][i]) for j in act];ids,f,oc=map(list,zip(*fs))
  A=np.stack([gs[j][2][i] for j in act]);G=np.stack([gs[j][3][i] for j in act]);B=np.array([gs[j][4][i] for j in act],np.float32)
  o,hn=net.enc(ev.T(ids,DEV,torch.long)[:,None],ev.T(f,DEV,torch.float32)[:,None],ev.T(G,DEV)[:,None],hid.index_select(1,aa));hid.index_copy_(1,aa,hn)
  if any(x==63 for x in oc):raise ValueError('joint previous row blocked')
  o=o[:,0];mpro=net.lane_logits(o,ev.T(oc,DEV,torch.long)).softmax(-1).cpu().numpy();mm=[draw(mpro[k],randoms[j])+1 for k,j in enumerate(act)]
  h,d,r=net.heads(o,ev.T(mm,DEV,torch.long),ev.T(A,DEV,torch.long));hp=h.sigmoid().cpu().numpy().astype(np.float64);dp=d.softmax(-1).cpu().numpy().astype(np.float64)
  ds=durations(net,A,B,r.cpu().numpy() if r is not None else None,reps);D=np.concatenate([np.zeros((*ds.shape[:-1],1),dtype=np.int64),ds],-1)
  for k,j in enumerate(act):
   st=ss[j];t=int(gs[j][0][i]);nx=int(gs[j][0][i+1]) if i+1<len(gs[j][0]) else None
   m=mm[k];assert not m&oc[k];cols=list(COL[m])
   w=np.concatenate([(1-hp[k,cols])[:,None],hp[k,cols,None]*dp[k,cols]],-1);ns,con=joint_lane(st,t,nx,cols,w,D[k,cols],randoms[j]);ct['conditioned_rows']+=int(con);ct['scheduled']+=1
   assert sum(1<<c for c,_ in ns)==m
   if nx is not None and all(st.ends[c]>nx or any(k==c and t+n>nx for k,n in ns) for c in range(6)):raise ValueError('joint deadlock')
   p[j].update(t,ns,st,nx);st.advance(t,ns)
  if i and i%1500==0:log('rollout',branch=label,jitter=jitter,index=i,longest=N)
  if i%250==0 and stop():raise KeyboardInterrupt('STOP')
 out=old.pf_report(old.aggregate(p,[x[0] for x in data]));out['scheduler']=dict(ct);out['jitter']=jitter;return out
def check():
 rng=np.random.default_rng(41);N=0
 # Random synthetic grids and non-grid release times, including short gaps (1ms), exact anchors, beyond grid and tails.
 for i in range(100):
  ts=np.r_[0,np.cumsum(rng.integers(1,701,size=int(rng.integers(2,60))))];beat=np.full(len(ts),float(rng.integers(250,1200)));A,f,B=clock_arrays(ts,beat)
  for x in range(len(A)):
   for n in list(A[x][A[x]>0])+list(rng.integers(1,18000,size=4)):
    c,r=rel_target(int(n),A[x],float(B[x]));dn=decode_target(c,r,A[x],float(B[x]));assert abs(dn-int(n))<=1
    assert rel_legal(torch.as_tensor(A[x]))[c];N+=1
 # Fully occupied six LN remain allowed if one releases exactly at next event; non-grid positive length supported; no post shortening.
 st=State();w=np.ones((6,3),np.float64);ds=np.array([[0,49 if j==0 else 65,100] for j in range(6)])
 rr=random.Random(41);legal_six=0
 for i in range(3000):
  ns,k=joint_lane(st,0,50,list(range(6)),w,ds,rr);assert k and len(ns)==6 and all(d in ds[c] for c,d in ns) and any(d<=50 for c,d in ns)
  legal_six+=int(all(d>0 for c,d in ns))
 assert legal_six>0
 return {'random_positive_exact_and_nongrid_tails_roundtrip':N,'conditioned_synthetic_draws':3000,'legal_simultaneous_six_LN':legal_six}
def makefolds():
 fit,excluded=old.split();gs=sorted({x['song_group'] for x in fit},key=lambda g:hashlib.sha256(('feedback-cv37-v1:'+g).encode()).hexdigest());assert len(gs)==81
 stored=json.loads((CV/'folds.json').read_text(encoding='utf8'));data=[prep(x) for x in old.charts(fit)];folds=[]
 for j in range(3):
  s=set(gs[j::3]);assert s==set(stored[j]['fold_diag_groups'])
  tr=[x for x in data if x[0] not in s];te=[x for x in data if x[0] in s];assert (len({x[0] for x in tr}),len({x[0] for x in te}))==(54,27)
  # explicit train-fold identity disjointness for all four identities
  a=[r for r in fit if r['song_group'] not in s];b=[r for r in fit if r['song_group'] in s]
  for k in ('pack_sha256','event_sha256','audio_sha256','chart_sha256'):
   assert not {r[k] for r in a if r[k]}&{r[k] for r in b if r[k]}
  folds.append((tr,te))
 return folds
def macro(per):return {k:ev.fmean(v[k] for v in per.values()) for k in next(iter(per.values()))}
def combine(folds):
 truth={};armout={a:{'teacher':{},'roll':{},'count':Counter(),'full':Counter()} for a in ('absolute','clock','relative')}
 for f in folds:
  truth.update(f['reference']['per_group'])
  for k,d in armout.items():
   r=f['arms'][k];d['teacher'].update(r['teacher']);d['roll'].update(r['rollout']['per_group']);d['count'].update(r['rollout']['counts']);d['full'].update(r['rollout']['full_hold_counts'])
 assert len(truth)==81
 out={k:{'teacher':macro(v['teacher']),'rollout':macro(v['roll']),'counts':dict(v['count']),'full_hold_counts':dict(v['full'])} for k,v in armout.items()}
 err={}
 for k,d in armout.items():
  err[k]={q:ev.fmean(abs(v[q]-truth[g][q]) for g,v in d['roll'].items()) for q in ('with_active_hold_per_grid_row','ln_per_head','ln500_per_head','triple_per_emitted_row','fourplus_per_emitted_row','heads_per_grid','p95_peak_hand_in_preceding_1s','p95_heads_in_preceding_4s')}
 a,b,c=[out[x] for x in ('absolute','clock','relative')]
 gate={'all_rows_no_collision':all(v['counts']['rows']==v['counts']['grid']==175793 and v['counts']['violations']==0 for v in out.values()),
  'relative_lane_no_large_regress':c['teacher']['lane_bits']<=b['teacher']['lane_bits']+.02,
  'relative_LN_no_large_regress':c['teacher']['LN_bits']<=b['teacher']['LN_bits']+.02,
  'relative_tail_MAE_improves_10pct':c['teacher']['tail_mae_ms']<=.90*b['teacher']['tail_mae_ms'],
  'relative_next_clock_less_mismatch':c['teacher']['true_LN_next_occupancy_mismatch']<=b['teacher']['true_LN_next_occupancy_mismatch'],
  'relative_active_hold_group_abs_error_reduces_2pp':err['clock']['with_active_hold_per_grid_row']-err['relative']['with_active_hold_per_grid_row']>=.02,
  'relative_triple_group_error_not_worse_gt_1pp':err['relative']['triple_per_emitted_row']-err['clock']['triple_per_emitted_row']<=.01}
 return {'scope':'Previously used 81 groups grouped CV; no independent test, time-grid only','reference':macro(truth),'arms':out,'group_abs_error':err,'gate':gate,'warrants_retest':all(gate.values()),'deployment':False}
def main():
 global T0,LAST;T0=time.monotonic();LAST=0
 if os.name=='nt':ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
 seq.setup();torch.cuda.set_per_process_memory_fraction(.12);health();tests=check();log('synthetic_checks',**tests);write('tests.json',tests)
 folds=makefolds();results=[]
 for j,(fit,diag) in enumerate(folds,1):
  reps=seq.pack_reps(fit);ref=old.pf_report(old.collect_profiles(diag));res={'fold':j,'fit':seq.coverage(fit),'diagnostic':seq.coverage(diag),'reference':ref,'arms':{}}
  log('fold_start',fold=j,fit=res['fit'],diagnostic=res['diagnostic'])
  for arm in ('absolute','clock','relative'):
   net=train(fit,j,arm,reps);log('model_parameters',fold=j,arm=arm,parameters=sum(v.numel() for v in net.parameters()))
   teacher0=teacher(net,diag,reps);r=rollout(net,diag,reps,f'{j}-{arm}');z={'teacher':teacher0,'rollout':r,'checkpoint_sha256':seq.sha(HERE/f'f{j}-{arm}.pt')}
   if j==1 and arm in ('clock','relative'):
    # Structural and distribution sensitivity to grid-only jitter, not matched reference chart metric.
    z['jitter_rollout']=rollout(net,diag,reps,f'{j}-{arm}-jitter',True)
   res['arms'][arm]=z;write(f'fold{j}-partial.json',res)
   log('arm_done',fold=j,arm=arm,teacher=macro(teacher0),LN=r['macro']['ln_per_head'],long=r['macro']['ln500_per_head'],active=r['macro']['with_active_hold_per_grid_row'],six=r['full_hold_counts']['six_after'],new_six=r['full_hold_counts']['whole_six_ln_current'],triple=r['macro']['triple_per_emitted_row'],heads=r['counts']['heads'])
   del net;torch.cuda.empty_cache()
  results.append(res)
 out=combine(results);write('result.json',out);log('done',elapsed_s=round(time.monotonic()-T0,2),gate=out['gate'],peak_allocated_MiB=round(torch.cuda.max_memory_allocated()/2**20,1));health()
if __name__=='__main__':main()
