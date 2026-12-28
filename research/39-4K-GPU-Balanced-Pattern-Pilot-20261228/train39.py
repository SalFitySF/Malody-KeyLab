"""One paired conditional 4K model experiment; frozen fit then one historical reserve evaluation.
No output chart/audio, no validation/sealed sources, no prior weights.
"""

# Private receipt values are intentionally not distributed.
import sys as _keylab_sys
from pathlib import Path as _keylab_Path
_keylab_sys.path.insert(0, str(_keylab_Path(__file__).resolve().parent.parent))
from local_receipts import digest as _private_digest
import os
os.environ['OMP_NUM_THREADS']='2';os.environ['MKL_NUM_THREADS']='2'
import sys,ctypes,time,math,hashlib,io,csv,json,zipfile,itertools,bisect,subprocess
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
D=Path(__file__).resolve().parent;ROOT=D.parent
sys.dont_write_bytecode=True
H=lambda b:hashlib.sha256(b).hexdigest()
DEP=ROOT/'34-4K-GPU-Pattern-Pressure-Pilot-20261228'/'train_pilot.py'
assert H(DEP.read_bytes())==_private_digest('39_train39_receipt_1')
sys.path.insert(0,str(DEP.parent))
from train_pilot import State,Net,DIM,BITS,OPTIONS
REG=_private_digest('39_train39_receipt_2')
MAN={'AM':('11-*/train.csv',_private_digest('39_train39_receipt_3')),
     'PM':('13-*/train.csv',_private_digest('39_train39_receipt_4')),
     'EveningFit':('23-Evening-Split-20261228/train.csv',_private_digest('39_train39_receipt_5'))}
SEED=281939;STEPS=1024;BS=2048;GPU_FRACTION=.20;DEV='cuda';T0=time.perf_counter();WATCH=[]
FAMS=('Jack-related','Tech-related','Speed-related','Stream-related');SUP='Unassigned/support'
RARE=('heavy_anchor','quick_repeat','short_hand_load','four_second_hand_load','recovery_after_hand','speed_scatter_or_ladder')
METRICS=('repeat50_180','singleton_jack3','heavy_anchor2','triple_same_mask','speed_scatter','speed_ladder4','short_hand_peak','sustained_onehand','recovery_after_hand12')
PRESS=('repeat50_180','singleton_jack3','heavy_anchor2','short_hand_peak','sustained_onehand','recovery_after_hand12')
KEY_GUARD=('heavy_anchor2','speed_scatter','speed_ladder4')
FLOOR=.005
def log(stage,**kw):print(json.dumps(dict(stage=stage,s=round(time.perf_counter()-T0,2),**kw),ensure_ascii=True),flush=True)
def write(n,x):
 with (D/n).open('x',encoding='utf8')as f:json.dump(x,f,indent=2,allow_nan=False)
def priority():
 if os.name=='nt':
  k=ctypes.WinDLL('kernel32',use_last_error=True);k.GetCurrentProcess.restype=ctypes.c_void_p
  k.SetPriorityClass.argtypes=(ctypes.c_void_p,ctypes.c_uint);k.GetPriorityClass.argtypes=(ctypes.c_void_p,)
  h=k.GetCurrentProcess();k.SetPriorityClass(h,0x4000)
  assert k.GetPriorityClass(h)==0x4000
def watch(tag):
 a=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,memory.free,memory.used,temperature.gpu','--format=csv,noheader,nounits'],text=True).strip().splitlines()[0].split(',')
 r=dict(tag=tag,name=a[0].strip(),mem_total_MiB=float(a[1]),free_MiB=float(a[2]),used_MiB=float(a[3]),temp_C=float(a[4]))
 if torch.cuda.is_initialized():r.update(torch_peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,torch_reserved_MiB=torch.cuda.memory_reserved()/2**20)
 WATCH.append(r);log('gpu',**r)
 if r['free_MiB']<1200 or r['temp_C']>=85 or (D/'STOP').exists():raise RuntimeError('resource stop condition')
def rc(b):return list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))))
def manifests():
 raw=(ROOT/'36-4K-Style-Coverage-Audit-20261228'/'train-candidate-registry.csv').read_bytes()
 assert H(raw)==REG
 rs=[r for r in rc(raw) if r['role']in ('future_fit_candidate','prior_exposed_internal_reserve')]
 index={}
 for name,(pat,dgst)in MAN.items():
  fs=list(ROOT.glob(pat));assert len(fs)==1;raw=fs[0].read_bytes();assert H(raw)==dgst
  for r in rc(raw):
   ch=r['chart_sha256'];index[(name,ch)]=r
 p34=json.loads((ROOT/'34-4K-GPU-Pattern-Pressure-Pilot-20261228'/'partition.json').read_bytes())
 forbidden=set(p34['diagnostic_groups'])
 fit=[];diag=[]
 for a in rs:
  r=index[(a['source'],a['chart_sha256'])].copy()
  assert (r.get('group')or r.get('song_group'))==a['source_group']
  if a['source']=='AM':assert r['split']=='train';r['pack']=r['relpack']
  elif a['source']=='PM':assert (r['status'],r['keys'],r['mode'],r['specialstyle'])==('4K_new_candidate','4','3','0')
  elif a['source']=='EveningFit':assert r['split']=='train' and r['song_group']not in forbidden and (r['status'],r['keys'],r['mode'],r['specialstyle'])==('ordinary_candidate','4','3','0')
  else:raise AssertionError('non-direct dataset')
  r['g']=a['union_group'];r['labels']=a['family_memberships'].split(';');r['source']=a['source']
  (fit if a['role']=='future_fit_candidate'else diag).append(r)
 assert (len(fit),len(diag))==(809,110)
 assert (len({r['g']for r in fit}),len({r['g']for r in diag}))==(195,32)
 for k in ('g','chart_sha256','event','event_sha256','audio_sha256','pack_sha256','pack','song_group','group'):
  assert not {r[k]for r in fit if r.get(k)}&{r[k]for r in diag if r.get(k)},k
 return fit,diag
def group_family(rows):
 out=defaultdict(set)
 for r in rows:out[r['g']].update(r['labels'])
 # A multifamily label group remains mixed support for the sampler; no forced label.
 return {g:(next(iter(ls)) if len(ls)==1 and ls<=set(FAMS) else SUP)for g,ls in out.items()},out
def parse(r):
 base=(ROOT/'data-incoming').resolve();p=(base/r['pack']).resolve();assert p.is_relative_to(base) and p.suffix.lower()=='.osz' and r['member'].lower().endswith('.osu')
 with zipfile.ZipFile(p)as z:
  info=z.getinfo(r['member']);assert info.file_size<32*2**20;raw=z.read(info)
 assert H(raw)==r['chart_sha256']
 sect='';meta={};red=[];rows={}
 for line in raw.decode('utf-8-sig','replace').splitlines():
  line=line.strip()
  if not line or line.startswith('//'):continue
  if line.startswith('['):sect=line;continue
  if sect in ('[General]','[Difficulty]') and ':' in line:
   k,v=line.split(':',1);meta[k.strip()]=v.strip()
  elif sect=='[TimingPoints]':
   v=line.split(',');t,bl=float(v[0]),float(v[1])
   if math.isfinite(bl) and bl>0 and (len(v)<7 or v[6].strip()=='1'):assert math.isfinite(t);red.append((t,bl))
  elif sect=='[HitObjects]':
   v=line.split(',');x,t,typ=int(v[0]),int(v[2]),int(v[3]);c=min(3,x*4//512)
   assert 0<=x<=512 and (typ&129)in(1,128)
   ln=int(v[5].split(':',1)[0])-t if typ&128 else 0
   assert not typ&128 or ln>0
   d=rows.setdefault(t,{});assert c not in d;d[c]=ln
 assert int(meta.get('Mode','-1'))==3 and float(meta.get('CircleSize','-1'))==4 and int(meta.get('SpecialStyle','0'))==0 and rows and red
 red.sort();ptr=0;anchor,bl=red[0];until=[-10**12]*4;out=[]
 for t,d in sorted(rows.items()):
  while ptr<len(red) and red[ptr][0]<=t:anchor,bl=red[ptr];ptr+=1
  assert all(until[c]<=t for c in d)
  for c,n in d.items():until[c]=t+n
  out.append((t,bl,((t-anchor)/bl)%1,tuple(sorted(d.items()))))
 if r.get('heads'):assert sum(len(x[3])for x in out)==int(r['heads'])
 if r.get('ln_heads'):assert sum(n>0 for x in out for _,n in x[3])==int(r['ln_heads'])
 return out
# Masks may contain only the given row width and all explicitly fixed source LN heads.
LEGAL=np.zeros((16,16,5),np.uint16)
for busy,fixed,width in itertools.product(range(16),range(16),range(1,5)):
 LEGAL[busy,fixed,width]=sum(1<<(m-1)for m in range(1,16)if not m&busy and m&fixed==fixed and m.bit_count()==width)
def allowed(logits,b):
 mask=torch.bitwise_and(b.long().unsqueeze(1),1<<torch.arange(15,device=logits.device))==0
 return logits.masked_fill(mask,-1e9)
def nmask(notes):return sum(1<<c for c,n in notes)
def fmask(notes):return sum(1<<c for c,n in notes if n>0)
def rare_flags(s,t,notes,previous): # all training target events or legal input contexts; not categorical model input
 mask=nmask(notes);w=len(notes);r=s.flags(t)[mask-1];left=sum(c<2 for c,n in notes);right=w-left
 h=[len(s.press[1][0])+left,len(s.press[1][1])+right]
 h4=[len(s.press[2][0])+left,len(s.press[2][1])+right]
 heavy=False
 if w>=3 and len(s.hist)>=2:
  (a,x),(b,y)=s.hist[0],s.hist[1]
  heavy=x.bit_count()>=3 and y.bit_count()>=3 and (mask&x&y).bit_count()>=2 and 55<=t-a<=220 and 55<=a-b<=220
 local=any(k>=12 and k/max(1,sum(h))>=.65 and k>=1.5*max(1,l/4) for k,l in zip(h,h4))
 recover=previous is not None and t-max(previous[0],max(s.ends))>=500 and previous[1]>=12
 return (heavy,bool(r[2]),local,max(h4)>=40,recover,bool(r[7]or r[8])),max(h)
def prepare(rs,is_fit):
 X=[];Y=[];A=[];weights=[];group_chunks=defaultdict(list);res=[];N=0;all_rows=0;det_rows=0;raw_count=Counter()
 for j,r in enumerate(rs):
  chart=parse(r);s=State();xx=[];yy=[];aa=[];rr=[];prev=None
  for t,bl,ph,notes in chart:
   x,b=s.begin(t,bl,ph);m=nmask(notes);a=int(LEGAL[b,fmask(notes),len(notes)])
   assert a and (a&(1<<(m-1)))
   all_rows+=1;det=a.bit_count()==1;det_rows+=det
   if is_fit:
    if not det:
     rare,h=rare_flags(s,t,notes,prev);xx.append(x);yy.append(m-1);aa.append(a);rr.append(rare)
    else:
     h=max(len(s.press[1][0])+sum(c<2 for c,n in notes),len(s.press[1][1])+sum(c>=2 for c,n in notes))
   else:xx.append(x);yy.append(m-1);aa.append(a)
   prev=(t,h if is_fit else 0);s.step(t,notes)
  x=np.asarray(xx,np.float32).reshape(-1,DIM);y=np.asarray(yy,np.int64);a=np.asarray(aa,np.int32)
  if is_fit:
   rrz=np.asarray(rr,np.bool_).reshape(-1,len(RARE))
   X.append(x);Y.append(y);A.append(a);group_chunks[r['g']].append((N,N+len(x),rrz));N+=len(x)
   for k,n in zip(RARE,rrz.sum(0)):raw_count[k]+=int(n)
  else:res.append((r['g'],r['labels'],x,y,a,chart))
  if (j+1)%100==0:log('prepared',scope='fit'if is_fit else 'reserve_once',charts=j+1,total=len(rs));watch('prepare')
 if is_fit:
  return (np.concatenate(X),np.concatenate(Y),np.concatenate(A),group_chunks),dict(rows=all_rows,deterministic_rows=det_rows,ambiguous_rows=N,rare_ambiguous_row_hits=dict(raw_count))
 return res,dict(rows=all_rows,deterministic_rows=det_rows,ambiguous_rows=all_rows-det_rows)
def distributions(group_chunks,family,N):
 baseline=np.zeros(N,np.float64);balanced=np.zeros(N,np.float64);nums=Counter(family.values());G=len(family);assert G==195 and set(group_chunks)==set(family)
 support_mass=nums[SUP]/G
 family_mass={k:(support_mass if k==SUP else (1-support_mass)/4)for k in (*FAMS,SUP)}
 eligible=Counter();weights=Counter()
 for g,chunks in group_chunks.items():
  ids=np.concatenate([np.arange(lo,hi)for lo,hi,v in chunks]);flags=np.concatenate([v for lo,hi,v in chunks]);n=len(ids);assert n and len(flags)==n
  baseline[ids]=1/(G*n)
  count=flags.sum(0);active=count>0;k=int(active.sum())
  inside=np.full(n,1/n)
  if k:
   special=(flags[:,active]/count[active]).sum(1)/k
   inside=.75*inside+.25*special
   inside=np.minimum(inside,4/n);inside/=inside.sum()
  mass=family_mass[family[g]]/nums[family[g]]
  balanced[ids]=mass*inside
  for i,key in enumerate(RARE):
   eligible[key]+=int(count[i]>0)
   weights['base_expected_'+key]+=float(baseline[ids][flags[:,i]].sum())
   weights['balanced_expected_'+key]+=float(balanced[ids][flags[:,i]].sum())
 assert abs(baseline.sum()-1)<1e-9 and abs(balanced.sum()-1)<1e-9
 return baseline,balanced,dict(family_groups=dict(nums),base_mass={k:v/G for k,v in nums.items()},balanced_mass=family_mass,rare_groups=dict(eligible),expected_row_rates=dict(weights))
def fit(data,p,label):
 X,y,b,_=data;torch.manual_seed(SEED);model=Net().to(DEV);initial=H(b''.join(x.detach().cpu().numpy().tobytes()for x in model.state_dict().values()));opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.0003)
 rng=np.random.default_rng(SEED);cdf=p.cumsum();cdf[-1]=1.;hist=[];cur=0.;model.train();t0=time.perf_counter()
 for st in range(STEPS):
  if st%128==0:watch(label+'-step-'+str(st))
  z=np.searchsorted(cdf,rng.random(BS),side='right')
  x=torch.as_tensor(X[z],device=DEV);Y=torch.as_tensor(y[z],device=DEV);B=torch.as_tensor(b[z],device=DEV)
  opt.zero_grad(set_to_none=True);loss=F.cross_entropy(allowed(model(x),B),Y);assert torch.isfinite(loss);loss.backward();opt.step();cur+=float(loss.detach())/math.log(2)
  if (st+1)%128==0:hist.append(cur/128);log('train',arm=label,step=st+1,bits=hist[-1]);cur=0
 path=D/(label+'.pt');assert not path.exists()
 weights={k:v.detach().cpu()for k,v in model.state_dict().items()}
 torch.save(dict(state_dict=weights,seed=SEED,registry_sha=REG,width_conditional=True,fixed_LN=True),path)
 return model,dict(initial_sha256=initial,parameters=sum(p.numel()for p in model.parameters()),steps=STEPS,batch=BS,history_bits=hist,time_s=round(time.perf_counter()-t0,2),draws=STEPS*BS)
def teacher(m,res):
 out=defaultdict(lambda:[0,0.,0]);m.eval()
 with torch.no_grad():
  for g,ls,X,y,b,_ in res:
   for i in range(0,len(X),BS):
    s=slice(i,i+BS);amb=np.array([int(x).bit_count()>1 for x in b[s]],bool)
    if not amb.any():continue
    z=allowed(m(torch.as_tensor(X[s][amb],device=DEV)),torch.as_tensor(b[s][amb],device=DEV))
    ys=torch.as_tensor(y[s][amb],device=DEV);loss=F.cross_entropy(z,ys,reduction='sum')
    v=out[g];v[0]+=int(amb.sum());v[1]+=float(loss)/math.log(2);v[2]+=int((z.argmax(1)==ys).sum().item())
 return {g:dict(rows=n,NLL_bits=l/n,top1=t/n)for g,(n,l,t)in out.items()}
def profile(chart,masks):
 # Given widths/time and fixed source LN positions, all totals and pauses stay identical.
 times=[t for t,bl,ph,n in chart];ms=[int(m)for m in masks];n=len(times)
 assert len(ms)==n and all(m.bit_count()==len(chart[i][3]) for i,m in enumerate(ms))
 h=[[],[]];last=[None]*4;counts=Counter();den=Counter();end=-10**12
 for i,(t,bl,ph,notes)in enumerate(chart):
  m=ms[i];w=m.bit_count();hold=fmask(notes)
  assert m&hold==hold
  heads=[c for c in range(4)if m&(1<<c)]
  recent=any(last[c]is not None and 50<=t-last[c]<180 for c in heads)
  counts['repeat50_180']+=recent;den['repeat50_180']+=1
  for c in heads:h[c//2].append(t);last[c]=t
  counts['three_rows']+=w==3;counts['four_rows']+=w==4
  if i>=1 and 45<=t-times[i-1]<180 and w==ms[i-1].bit_count()==1:counts['speed_scatter']+=abs(m.bit_length()-ms[i-1].bit_length())>=2
  if i>=1 and 50<=t-times[i-1]<=180 and w==3 and ms[i-1].bit_count()==3:counts['triple_same_mask']+=m==ms[i-1]
  if i>=2:
   p,q=ms[i-2:i];a=times[i-1]-times[i-2];b=t-times[i-1];ws=[x.bit_count()for x in (p,q,m)]
   counts['singleton_jack3']+=bool(ws==[1,1,1] and p==q==m and 50<=a<180 and 50<=b<180)
   if min(ws)>=3 and 3 in ws and 55<=a<=220 and 55<=b<=220:counts['heavy_anchor2']+=(p&q&m).bit_count()>=2
   if ws==[4,4,4] and 55<=a<=220 and 55<=b<=220:counts['full_repeat3']+=1
  if i>=3:
   zz=ms[i-3:i+1]
   if all(x.bit_count()==1 for x in zz) and all(45<=times[k]-times[k-1]<180 for k in range(i-2,i+1)):
    z=[x.bit_length()for x in zz];counts['speed_ladder4']+=[v-u for u,v in itertools.pairwise(z)]in([1,1,1],[-1,-1,-1])
  # Frozen LN ends determine true empty recovery gaps.
  end=max([end]+[t+ln for c,ln in notes if ln])
  if i+1<n and times[i+1]-max(t,end)>=500:
   counts['empty_gap500']+=1
   num=max(bisect.bisect_right(a,t)-bisect.bisect_left(a,t-1000)for a in h)
   den['recovery_after_hand12']+=1;counts['recovery_after_hand12']+=num>=12
 for k in ('singleton_jack3','heavy_anchor2','triple_same_mask','speed_scatter','speed_ladder4'):den[k]=n
 def span(a,lo,hi):return bisect.bisect_left(a,hi)-bisect.bisect_left(a,lo)
 grid=list(range(times[0],times[-1]-999,250));hand_peak=[[span(v,t,t+1000)for t in grid]for v in h]
 den['sustained_onehand']=len(grid);durable=set()
 for q in hand_peak:
  for phase in range(4):
   run=[]
   for i in range(phase,len(grid),4):
    if q[i]>=10:run.append(i)
    else:
     if len(run)>=3:durable.update(run)
     run=[]
   if len(run)>=3:durable.update(run)
 counts['sustained_onehand']=len(durable)
 for i,t in enumerate(grid):
  if t-3000<times[0] or t+4000>times[-1]:continue
  den['short_hand_peak']+=1;total=hand_peak[0][i]+hand_peak[1][i]
  if total<1:continue
  for j,v in enumerate(h):
   now=hand_peak[j][i];pre=span(v,t-3000,t)/3;post=span(v,t+1000,t+4000)/3
   if now>=10 and now/total>=.65 and pre>=1 and post>=1 and now>=1.5*max(pre,post):
    counts['short_hand_peak']+=1;break
 return counts,den
def run_roll(m,res,seed):
 rng=np.random.default_rng(seed);states=[State()for _ in res];truths=[[]for _ in res];seqs=[[]for _ in res];model=m.cpu().eval()
 with torch.no_grad():
  for i in range(max(len(r[-1])for r in res)):
   if i%1024==0:watch('roll-step-'+str(i))
   ids=[j for j,r in enumerate(res)if i<len(r[-1])];xx=[];aa=[]
   for j in ids:
    t,bl,ph,n=res[j][-1][i];v,b=states[j].begin(t,bl,ph)
    a=int(LEGAL[b,fmask(n),len(n)]);assert a
    xx.append(v);aa.append(a)
   p=allowed(model(torch.as_tensor(np.asarray(xx,np.float32))),torch.as_tensor(np.asarray(aa,np.int32))).softmax(1).numpy()
   cdf=p.astype(np.float64).cumsum(1);cdf/=cdf[:,-1:];mask=1+(cdf<=rng.random((len(ids),1))).sum(1)
   for k,j,mk in zip(range(len(ids)),ids,mask):
    t,bl,ph,n=res[j][-1][i];mk=int(mk);assert aa[k]&(1<<(mk-1))
    hm=dict(n);notes=[(c,hm[c] if c in hm and hm[c]>0 else 0)for c in range(4)if mk&(1<<c)]
    assert len(notes)==len(n)
    # Only original LN heads and tails remain; taps are sampled with width invariant.
    assert set((c,v)for c,v in notes if v>0)==set((c,v)for c,v in n if v>0)
    states[j].step(t,notes);seqs[j].append(mk);truths[j].append(nmask(n))
 # Aggregate each chart once within group; same metric denominators in both arms.
 by=defaultdict(lambda:[Counter(),Counter(),Counter()]);invariants=Counter()
 for i,(g,ls,X,y,a,chart)in enumerate(res):
  T,Dn=profile(chart,truths[i]);P,E=profile(chart,seqs[i])
  assert Dn==E
  for key in ('three_rows','four_rows','full_repeat3','empty_gap500'):
   assert T[key]==P[key],key;invariants[key]+=T[key]
  v=by[g];v[0].update(T);v[1].update(P);v[2].update(Dn)
  invariants['rows']+=len(chart);invariants['heads']+=sum(len(x[3])for x in chart);invariants['LN_heads']+=sum(ln>0 for x in chart for c,ln in x[3])
 return {g:{k:dict(ref=a[k],pred=b[k],den=d[k])for k in METRICS}for g,(a,b,d)in by.items()},dict(invariants)
def summarized(teacher,roll,keep):
 t=[v for g,v in teacher.items()if g in keep];assert t
 out=dict(groups=len(t),ambiguous_rows=sum(x['rows']for x in t),NLL_bits=float(np.mean([x['NLL_bits']for x in t])),top1=float(np.mean([x['top1']for x in t])))
 out['metrics']={}
 for k in METRICS:
  rows=[v[k]for g,v in roll.items()if g in keep and v[k]['den']>0]
  out['metrics'][k]=dict(groups=len(rows),actual=float(np.mean([q['ref']/q['den']for q in rows]))if rows else None,
    sample=float(np.mean([q['pred']/q['den']for q in rows]))if rows else None,
    MAE=float(np.mean([abs(q['pred']-q['ref'])/q['den']for q in rows]))if rows else None)
 return out
def delta(a,b,k):
 x=a['metrics'][k]['MAE'];y=b['metrics'][k]['MAE']
 if x is None or y is None:return None
 return (y-x)/max(x,FLOOR)
def composite(a,b):
 return float(np.mean([d for k in METRICS if (d:=delta(a,b,k))is not None]))
def verdict(a,b):
 aa=a['summary'];bb=b['summary'];d={k:delta(aa,bb,k)for k in METRICS}
 per={k:dict(nll=b['by_family'][k]['NLL_bits']-a['by_family'][k]['NLL_bits'],
             normalized_composite=composite(a['by_family'][k],b['by_family'][k]))for k in FAMS}
 checks=dict(teacher_NLL_delta_le_005=bb['NLL_bits']-aa['NLL_bits']<=.05,
             normalized_composite_le_minus005=composite(aa,bb)<=-.05,
             at_least_two_pressure_improvements=sum(d[k] is not None and d[k]<=-.05 for k in PRESS)>=2,
             key_metrics_no_worse_010=all(d[k] is not None and d[k]<=.10 for k in KEY_GUARD),
             no_weak_family_NLL_delta_gt_010=all(x['nll']<=.10 for x in per.values()),
             no_weak_family_composite_gt_010=all(x['normalized_composite']<=.10 for x in per.values()),
             exact_width_LN_pause_invariants=a['invariants']==b['invariants'])
 return dict(checks=checks,delta_teacher=bb['NLL_bits']-aa['NLL_bits'],normalized_composite=composite(aa,bb),
             normalized_metric_delta=d,per_weak_family=per,decision='advance_independent_evaluation_only'if all(checks.values())else 'archive_no_change',deploy=False)
def selftest():
 assert int(LEGAL[0,0,4])==(1<<14) and int(LEGAL[0,0,3]).bit_count()==4 and int(LEGAL[1,0,3]).bit_count()==1 and not LEGAL[1,1,1]
 x=[(i*95,500.,0.,((i%4,0),))for i in range(4)]
 y=[1,2,4,8];p,d=profile(x,y);assert p['speed_ladder4']==1 and p['repeat50_180']==0
 p,d=profile(x,[1,1,1,1]);assert p['singleton_jack3']==2 and p['repeat50_180']==3 and not p['speed_ladder4']
 # Both release fixed LN and rest counts invariant in conditional modes; no headings added.
 z=[(0,500.,0.,((0,500),(2,0))),(100,500.,.2,((1,0),)),(1200,500.,.4,((0,0),))]
 a,_=profile(z,[5,2,1]);b,_=profile(z,[3,8,8]);assert a['empty_gap500']==b['empty_gap500']==1
 log('selftest_pass')
def main():
 priority();torch.set_num_threads(2);torch.set_num_interop_threads(1);selftest()
 if '--selftest'in sys.argv:return
 watch('before_cuda');assert torch.cuda.is_available();torch.cuda.set_per_process_memory_fraction(GPU_FRACTION,0)
 log('cuda',torch=torch.__version__,gpu=torch.cuda.get_device_name(0),limit=GPU_FRACTION)
 fitrows,resrows=manifests();ff,fl=group_family(fitrows);df,dl=group_family(resrows)
 assert dict(Counter(ff.values()))=={'Jack-related':25,'Tech-related':18,'Speed-related':40,'Stream-related':14,SUP:98}
 write('split.json',dict(registry=REG,fit_groups=sorted(ff),reserve_groups=sorted(df),fit_count=len(fitrows),reserve_count=len(resrows),fit_family=dict(Counter(ff.values())),reserve_family=dict(Counter(df.values())),scope='fit role only through both training runs; reserve chart contents read only after both frozen'))
 data,counts=prepare(fitrows,True);base,bal,stats=distributions(data[-1],ff,len(data[0]))
 write('training-distribution.json',dict(counts=counts,distribution=stats))
 models={};tr={}
 for name,p in [('base',base),('balanced',bal)]:
  models[name],tr[name]=fit(data,p,name);watch(name+'-frozen')
 assert tr['base']['initial_sha256']==tr['balanced']['initial_sha256']
 write('training-receipt.json',tr)
 # Exactly one reserve evaluation, after both checkpoints are frozen.
 log('freeze_both_then_read_reserve_once');del data,base,bal
 res,rcount=prepare(resrows,False);result={}
 for name,m in models.items():
  teacher_data=teacher(m,res);rr,inv=run_roll(m,res,SEED+77)
  assert set(teacher_data)==set(rr)==set(df)
  result[name]=dict(summary=summarized(teacher_data,rr,set(df)),by_family={k:summarized(teacher_data,rr,{g for g,ls in dl.items()if k in ls})for k in FAMS},teacher_by_group=teacher_data,roll_by_group=rr,invariants=inv)
  log('evaluate_once',arm=name,NLL_bits=result[name]['summary']['NLL_bits']);watch(name+'-evaluated')
 dec=verdict(result['base'],result['balanced'])
 write('result.json',dict(scope='conditional lane-only, original time/width/LN scaffold; historical reserve, not unseen music or independent style/Dan test',fit=counts,reserve=rcount,training=tr,results=result,verdict=dec,
       resource=dict(watch=WATCH,peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,total_s=round(time.perf_counter()-T0,2))))
 log('complete',decision=dec['decision'],checks=dec['checks'])
if __name__=='__main__':main()
