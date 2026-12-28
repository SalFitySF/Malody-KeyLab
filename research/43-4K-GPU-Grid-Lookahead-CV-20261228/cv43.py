"""4K conditional lane-only CV: only known candidate-time-grid lookahead, no prior checkpoint.
Two fixed mother-song folds inside #36 809/195 future_fit only. No #39 reserve or #34 diagnostic raw reads.
"""

# Private receipt values are intentionally not distributed.
import sys as _keylab_sys
from pathlib import Path as _keylab_Path
_keylab_sys.path.insert(0, str(_keylab_Path(__file__).resolve().parent.parent))
from local_receipts import digest as _private_digest
import os
os.environ['OMP_NUM_THREADS']='2';os.environ['MKL_NUM_THREADS']='2'
import sys,ctypes,time,hashlib,json,csv,io,math,subprocess,itertools
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np, torch
from torch import nn
from torch.nn import functional as F
D=Path(__file__).resolve().parent; ROOT=D.parent
sys.dont_write_bytecode=True
H=lambda b:hashlib.sha256(b).hexdigest()
DEP=ROOT/'39-4K-GPU-Balanced-Pattern-Pilot-20261228'/'train39.py'
assert H(DEP.read_bytes())==_private_digest('43_cv43_receipt_1')
sys.path.insert(0,str(DEP.parent))
from train39 import (parse,State,nmask,fmask,LEGAL,allowed,teacher,profile,summarized,composite,delta,FAMS,SUP,PRESS,KEY_GUARD,METRICS,MAN,REG,group_family,priority)
OLD_DIM=33;DIM=38;STEPS=1024;BS=2048;SEED=281943;DEV='cuda';CAP=.20;T0=time.perf_counter();WATCH=[]
def log(stage,**kw):print(json.dumps(dict(stage=stage,s=round(time.perf_counter()-T0,2),**kw),ensure_ascii=True),flush=True)
def watch(tag):
 a=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,memory.free,memory.used,temperature.gpu','--format=csv,noheader,nounits'],text=True).strip().splitlines()[0].split(',')
 r=dict(tag=tag,name=a[0].strip(),mem_total_MiB=float(a[1]),free_MiB=float(a[2]),used_MiB=float(a[3]),temp_C=float(a[4]))
 if torch.cuda.is_initialized():r.update(torch_peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,torch_reserved_MiB=torch.cuda.memory_reserved()/2**20)
 WATCH.append(r);log('gpu',**r)
 if r['free_MiB']<1200 or r['temp_C']>=85 or (D/'STOP').exists():raise RuntimeError('resource stop guard')
def write(name,v):
 with (D/name).open('x',encoding='utf8')as f:json.dump(v,f,indent=2,allow_nan=False)
def rc(b):return list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))))
def fit_only():
 raw=(ROOT/'36-4K-Style-Coverage-Audit-20261228'/'train-candidate-registry.csv').read_bytes();assert H(raw)==REG
 role=[r for r in rc(raw) if r['role']=='future_fit_candidate'];assert len(role)==809
 index={}
 for name,(pat,dgst)in MAN.items():
  p=list(ROOT.glob(pat));assert len(p)==1
  b=p[0].read_bytes();assert H(b)==dgst
  for a in rc(b):index[(name,a['chart_sha256'])]=a
 exclusions=set(json.loads((ROOT/'34-4K-GPU-Pattern-Pressure-Pilot-20261228'/'partition.json').read_bytes())['diagnostic_groups'])
 out=[]
 for x in role:
  r=index[(x['source'],x['chart_sha256'])].copy();assert (r.get('group')or r.get('song_group'))==x['source_group']
  if x['source']=='AM':assert r['split']=='train';r['pack']=r['relpack']
  elif x['source']=='PM':assert (r['status'],r['keys'],r['mode'],r['specialstyle'])==('4K_new_candidate','4','3','0')
  elif x['source']=='EveningFit':assert r['split']=='train' and r['song_group']not in exclusions and (r['status'],r['keys'],r['mode'],r['specialstyle'])==('ordinary_candidate','4','3','0')
  else:raise AssertionError('not allowed direct fit')
  r['g']=x['union_group'];r['labels']=x['family_memberships'].split(';');r['source']=x['source'];out.append(r)
 assert len({r['g']for r in out})==195 and len({r['chart_sha256']for r in out})==809
 return out
def partition(rows):
 f,l=group_family(rows);assert len(f)==195
 by=defaultdict(list);fold={}
 for g,k in f.items():by[k].append(g)
 for k,gs in by.items():
  for i,g in enumerate(sorted(gs,key=lambda a:H(('grid43-fold-v1\0'+a).encode()))):fold[g]=i%2
 a=[x for x in rows if fold[x['g']]==0];b=[x for x in rows if fold[x['g']]==1]
 for k in ('g','chart_sha256','event','event_sha256','audio_sha256','pack_sha256','pack','song_group','group'):
  assert not {r[k]for r in a if r.get(k)}&{r[k]for r in b if r.get(k)},k
 assert Counter(fold.values())=={0:98,1:97}
 return fold,f,l
def grid_features(times):
 """ONLY int time list; no row contents, keys, previous model state, LN or width.
 Next-k absent -> gap5000ms. Counts use future distinct rows in [current,current+w), excluding current."""
 ts=np.asarray(times,dtype=np.int64)
 assert ts.ndim==1 and ts.size and (np.diff(ts)>0).all()
 n=ts.size;idx=np.arange(n)
 xx=[]
 for k in (1,2,4):
  dt=np.full(n,5000.,dtype=np.float64)
  if n>k:dt[:-k]=ts[k:]-ts[:-k]
  xx.append(np.minimum(5.,np.log1p(dt/50.))/5.)
 for w,cap in ((500,12),(1000,24)):
  ct=np.searchsorted(ts,ts+w,side='left')-idx-1
  xx.append(np.minimum(cap,ct)/cap)
 return np.stack(xx,1).astype(np.float32)
class Model(nn.Module):
 def __init__(self,look):
  super().__init__();self.look=look;self.m=nn.Sequential(nn.Linear(DIM,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,15))
 def forward(self,x):
  if not self.look:
   x=x.clone();x[:,OLD_DIM:]=0.
  return self.m(x)
def prepare(rows):
 result=[];counts=Counter()
 for i,r in enumerate(rows):
  chart=parse(r);ts=[t for t,bl,ph,n in chart];future=grid_features(ts);s=State();X=[];Y=[];A=[]
  for j,(t,bl,ph,n)in enumerate(chart):
   x,b=s.begin(t,bl,ph);mask=nmask(n);a=int(LEGAL[b,fmask(n),len(n)])
   assert a and (a&(1<<(mask-1)))
   X.append(x);Y.append(mask-1);A.append(a);counts['rows']+=1;counts['ambiguous_rows']+=a.bit_count()>1
   s.step(t,n)
  X=np.concatenate((np.asarray(X,np.float32).reshape(-1,OLD_DIM),future),axis=1)
  result.append((r['g'],r['labels'],X,np.asarray(Y,np.int64),np.asarray(A,np.int32),chart))
  if (i+1)%100==0:log('prepared_fit_only',charts=i+1,total=len(rows));watch('prepare')
 return result,dict(counts)
def train_matrix(rows):
 X=[];Y=[];A=[];groups=[]
 for g,ls,x,y,a,chart in rows:
  mask=np.array([int(z).bit_count()>1 for z in a],bool)
  X.append(x[mask]);Y.append(y[mask]);A.append(a[mask]);groups.append(g)
 n=Counter()
 for g,x in zip(groups,X):n[g]+=len(x)
 assert all(n.values())
 w=np.concatenate([np.full(len(x),1/(len(n)*n[g]))for x,g in zip(X,groups)])
 assert abs(w.sum()-1)<1e-10
 return np.concatenate(X),np.concatenate(Y),np.concatenate(A),w
def train(matrix,fold,look):
 seed=SEED+fold;label='lookahead'if look else 'base';torch.manual_seed(seed);m=Model(look).to(DEV)
 initial=H(b''.join(x.detach().cpu().numpy().tobytes()for x in m.state_dict().values()))
 opt=torch.optim.AdamW(m.parameters(),lr=.0015,weight_decay=.0003);rng=np.random.default_rng(seed)
 X,y,a,w=matrix;cdf=w.cumsum();cdf[-1]=1;hist=[];cur=0.;t0=time.perf_counter()
 for st in range(STEPS):
  if st%128==0:watch('fold'+str(fold)+'-'+label+'-'+str(st))
  z=np.searchsorted(cdf,rng.random(BS),side='right')
  x=torch.as_tensor(X[z],device=DEV);Y=torch.as_tensor(y[z],device=DEV);b=torch.as_tensor(a[z],device=DEV)
  opt.zero_grad(set_to_none=True);loss=F.cross_entropy(allowed(m(x),b),Y);assert torch.isfinite(loss);loss.backward();opt.step();cur+=float(loss.detach())/math.log(2)
  if (st+1)%128==0:hist.append(cur/128);log('train',fold=fold,arm=label,steps=st+1,bits=hist[-1]);cur=0
 path=D/('fold%d-%s.pt'%(fold,label));assert not path.exists()
 torch.save(dict(state_dict={k:v.detach().cpu()for k,v in m.state_dict().items()},seed=seed,fold=fold,lookahead=look,registry_sha256=REG,conditional_width_fixed_LN=True),path)
 return m,dict(initial_sha=initial,params=sum(p.numel()for p in m.parameters()),steps=STEPS,batch=BS,draws=STEPS*BS,time_s=round(time.perf_counter()-t0,2),history=hist)
def replay(m,res,seed,tag):
 rng=np.random.default_rng(seed);states=[State()for _ in res];seqs=[[]for _ in res];truths=[[]for _ in res]
 # Derive upcoming times from onset rows ONLY. No lookup into true y, masks, widths or LN in this array.
 ahead=[grid_features([t for t,bl,ph,n in x[-1]])for x in res];model=m.cpu().eval()
 with torch.no_grad():
  for i in range(max(len(x[-1])for x in res)):
   if i%1024==0:watch(tag+'-roll-'+str(i))
   ids=[j for j,x in enumerate(res)if i<len(x[-1])];X=[];A=[]
   for j in ids:
    t,bl,ph,n=res[j][-1][i];x,b=states[j].begin(t,bl,ph);a=int(LEGAL[b,fmask(n),len(n)]);assert a
    X.append(np.concatenate((np.asarray(x,np.float32),ahead[j][i])));A.append(a)
   p=allowed(model(torch.as_tensor(np.asarray(X,np.float32))),torch.as_tensor(np.asarray(A,np.int32))).softmax(1).numpy()
   cdf=p.astype(np.float64).cumsum(1);cdf/=cdf[:,-1:]
   masks=1+(cdf<=rng.random((len(ids),1))).sum(1)
   for k,j,mk in zip(range(len(ids)),ids,masks):
    t,bl,ph,n=res[j][-1][i];mk=int(mk);assert A[k]&(1<<(mk-1))
    hm=dict(n);notes=[(c,hm.get(c,0))for c in range(4)if mk&(1<<c)]
    assert len(notes)==len(n) and {(c,v)for c,v in notes if v>0}=={(c,v)for c,v in n if v>0}
    states[j].step(t,notes);seqs[j].append(mk);truths[j].append(nmask(n))
 grouped=defaultdict(lambda:[Counter(),Counter(),Counter()]);fixed=Counter()
 for i,(g,ls,x,y,a,chart)in enumerate(res):
  T,Dn=profile(chart,truths[i]);P,E=profile(chart,seqs[i]);assert Dn==E
  for k in ('three_rows','four_rows','full_repeat3','empty_gap500'):assert T[k]==P[k];fixed[k]+=T[k]
  v=grouped[g];v[0].update(T);v[1].update(P);v[2].update(Dn)
  fixed['rows']+=len(chart);fixed['heads']+=sum(len(x[3])for x in chart);fixed['LN_heads']+=sum(v>0 for x in chart for c,v in x[3])
 return {g:{k:dict(ref=a[k],pred=b[k],den=d[k])for k in METRICS}for g,(a,b,d)in grouped.items()},dict(fixed)
def fixture():
 # Synthetic, not a song. Wide timing margins keep fixed LN constraints valid after jitter.
 ts=[0,95,190,285,420,515,610,705,805,905,1005,1105,2300,2395,2490,2585,2680,2775,2870,2965,3800]
 patterns=[((0,310),(2,0)),((1,0),),((1,0),(3,0)),((2,0),),((0,0),(3,0)),((1,0),),((2,0),),((3,0),),
           ((0,0),(1,0),(2,0)),((0,0),(1,0),(3,0)),((0,0),(2,0),(3,0)),((0,0),(1,0),(2,0),(3,0)),
           ((0,0),),((3,0),),((0,0),),((2,0),),((0,0),(1,0),(2,0),(3,0)),((0,0),(1,0),(2,0),(3,0)),
           ((0,0),(1,0),(2,0),(3,0)),((1,0),),((3,0),)]
 jitter=[0,2,-3,1,-2,3,-1,2,0,-3,3,-1,1,-2,2,-3,0,3,-1,2,0]
 return [tuple((t+delta,500.,((t+delta)/500)%1,p)for t,delta,p in zip(ts,ds,patterns))for ds in ([0]*len(ts),jitter)]
def synthetic_model_check(m,fold,arm):
 f=fixture();ts=[x[0]for x in f[0]];jts=[x[0]for x in f[1]]
 assert np.max(np.abs(grid_features(ts)-grid_features(jts)))>0
 # Reverse / change otherwise valid future widths cannot enter a function accepting only times.
 # Width/LN scaffolds still independently determine legality for the current row.
 res=[('synthetic_s'+str(i),[],None,None,None,c)for i,c in enumerate(f)]
 _,fixed=replay(m,res,SEED+99+fold,'synthetic-'+arm)
 assert fixed['rows']==2*len(ts) and fixed['LN_heads']==2
 return dict(grid_jitter_ms_max=3,rows=fixed['rows'],heads=fixed['heads'],LN_heads=fixed['LN_heads'],invariants=True,not_playtest=True)
def one_summary(T,R,I,families):
 gs=set(T);assert gs==set(R)
 return dict(summary=summarized(T,R,gs),by_family={k:summarized(T,R,{g for g in gs if k in families[g]})for k in FAMS},
             teacher_by_group=T,roll_by_group=R,invariants=I)
def decision(a,b,folds):
 A=a['summary'];B=b['summary'];dd={k:delta(A,B,k)for k in METRICS}
 weak={k:dict(nll=b['by_family'][k]['NLL_bits']-a['by_family'][k]['NLL_bits'],composite=composite(a['by_family'][k],b['by_family'][k]))for k in FAMS}
 fs=[]
 for p in folds:
  A0=p['base']['summary'];B0=p['lookahead']['summary'];fs.append(dict(teacher=B0['NLL_bits']-A0['NLL_bits'],composite=composite(A0,B0)))
 checks=dict(OOF_teacher_improve_at_least_0005=B['NLL_bits']-A['NLL_bits']<=-.005,
             OOF_composite_improve_005=composite(A,B)<=-.05,
             at_least_two_pressure_metrics_improve=sum(dd[k] is not None and dd[k]<=-.05 for k in PRESS)>=2,
             no_heavy_scatter_ladder_delta_gt_010=all(dd[k]is not None and dd[k]<=.10 for k in KEY_GUARD),
             weak_family_teacher_no_worse_003=all(x['nll']<=.03 for x in weak.values()),
             weak_family_composite_no_worse_010=all(x['composite']<=.10 for x in weak.values()),
             folds_no_teacher_worse_003_composite_010=all(f['teacher']<=.03 and f['composite']<=.10 for f in fs),
             exact_invariants=a['invariants']==b['invariants'])
 return dict(checks=checks,teacher_delta=B['NLL_bits']-A['NLL_bits'],normalized_composite=composite(A,B),normalized_metric_delta=dd,fold_deltas=fs,weak_families=weak,
             decision='advance_to_new_independent_review_only'if all(checks.values())else 'archive_no_change',deploy=False)
def selftest():
 ts=[0,100,200,400,1000];x=grid_features(ts)
 assert x.shape==(5,5) and x[0,3]==3/12 and x[0,4]==3/24
 # No future content enters timestamps. Perturb the timestamp itself and only future fields change.
 u=grid_features([0,103,200,400,1000]);assert x[0,0]!=u[0,0] and x[0,1]==u[0,1] and x[-1,3]==u[-1,3]==0
 try:grid_features([0,100,100]);raise AssertionError('duplicate time accepted')
 except AssertionError as e:
  if str(e)=='duplicate time accepted':raise
 f=fixture()
 for ch in f:
  s=State()
  for t,bl,ph,notes in ch:
   _,busy=s.begin(t,bl,ph);mask=nmask(notes);assert int(LEGAL[busy,fmask(notes),len(notes)])&(1<<(mask-1));s.step(t,notes)
 log('synthetic_selftest_pass')
def main():
 priority();torch.set_num_threads(2);torch.set_num_interop_threads(1);selftest()
 if '--selftest'in sys.argv:return
 watch('before_cuda');assert torch.cuda.is_available();torch.cuda.set_per_process_memory_fraction(CAP,0)
 log('cuda',torch=torch.__version__,device=torch.cuda.get_device_name(0),limit=CAP)
 raw=fit_only();assignment,family,labels=partition(raw)
 write('folds.json',dict(registry=REG,scope='only 36 future_fit_candidate; fixed family-stratified SHA alternating two folds, historical train groups not a blind set',group_to_fold=assignment,
  per_fold={i:dict(groups=sum(x==i for x in assignment.values()),charts=sum(assignment[r['g']]==i for r in raw),families=dict(Counter(family[g]for g,v in assignment.items()if v==i)))for i in (0,1)}))
 data,counts=prepare(raw);allT={k:{}for k in ('base','lookahead')};allR={k:{}for k in ('base','lookahead')};allI={k:Counter()for k in ('base','lookahead')};folds=[];train_info={}
 for fold in (0,1):
  fit=[r for r in data if assignment[r[0]]!=fold];res=[r for r in data if assignment[r[0]]==fold]
  log('fold_begin',held_fold=fold,fit_charts=len(fit),diagnostic_charts=len(res))
  mat=train_matrix(fit);models={};tr={}
  for name,look in [('base',False),('lookahead',True)]:
   models[name],tr[name]=train(mat,fold,look);watch(name+'-frozen-fold'+str(fold))
  assert tr['base']['initial_sha']==tr['lookahead']['initial_sha']
  train_info[fold]=tr;del mat
  # No folds used for tuning. Both models for this fold are frozen before fold-specific evaluation.
  cur={}
  for name,m in models.items():
   T=teacher(m,res);R,I=replay(m,res,SEED+77+fold,'fold%d-%s'%(fold,name));sy=synthetic_model_check(m,fold,name)
   assert set(T)==set(R)=={g for g,v in assignment.items()if v==fold}
   assert not set(T)&set(allT[name])
   allT[name].update(T);allR[name].update(R);allI[name].update(I)
   cur[name]=one_summary(T,R,I,labels);cur[name]['synthetic_jitter']=sy
   log('fold_evaluate_once',fold=fold,arm=name,teacher_bits=cur[name]['summary']['NLL_bits'])
  folds.append(cur);del models
 totals={n:one_summary(allT[n],allR[n],dict(allI[n]),labels)for n in ('base','lookahead')}
 for n in totals:assert len(totals[n]['teacher_by_group'])==195
 d=decision(totals['base'],totals['lookahead'],folds)
 write('result.json',dict(scope='single-variable known true candidate-grid lookahead; current true width and source LN scaffold fixed; historical fit-only 2-fold OOF',prepared=counts,training=train_info,folds=folds,OOF=totals,verdict=d,
  resource=dict(watch=WATCH,peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,total_s=round(time.perf_counter()-T0,2))))
 log('done',decision=d['decision'],checks=d['checks'])
if __name__=='__main__':main()
