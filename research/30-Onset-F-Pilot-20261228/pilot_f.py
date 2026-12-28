"""Candidate F. Private local feature processing only, no music export or sealed split I/O."""

# Private receipt values are intentionally not distributed.
import sys as _keylab_sys
from pathlib import Path as _keylab_Path
_keylab_sys.path.insert(0, str(_keylab_Path(__file__).resolve().parent.parent))
from local_receipts import digest as _private_digest
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import collections as C,json,hashlib,sys,time,subprocess,math,zipfile
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;PREV=ROOT/'27-Onset-GPU-Prep-20261228';EPREV=ROOT/'29-Onset-E-Pilot-20261228'
sys.path[:0]=[str(EPREV),str(PREV)]
import gpu_onset as b,pilot_e as e,prep
import torch,numpy as np
from torch import nn
from torch.nn import functional as F
from scipy.special import expit
from scipy.ndimage import uniform_filter1d as ufilter,maximum_filter1d,minimum_filter1d
SEEDS=(122830,122831,122832);EPOCHS=6;STEPS=64;DEVICE='cuda'
def note(stage,**kw):
 v=json.dumps(dict(stage=stage,**kw));print(v,flush=True)
 with (HERE/'progress.jsonl').open('a',encoding='utf-8') as f:f.write(v+'\n')
def gstat():
 cmd=['nvidia-smi','--query-gpu=memory.used,memory.total,temperature.gpu,utilization.gpu','--format=csv,noheader,nounits']
 p=subprocess.run(cmd,capture_output=True,text=True,timeout=5,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0));prep.check(p.returncode==0,'GPU resource query unavailable')
 a=list(map(float,p.stdout.splitlines()[0].split(',')));return dict(used_mib=a[0],total_mib=a[1],temp_c=a[2],util_pct=a[3])
def ensure_resources():
 s=gstat()
 if s['total_mib']-s['used_mib']<2200 or s['temp_c']>=82:note('resource_stop',**s);return False
 return True
def _smooth(x,n):return ufilter(x,n,axis=0,mode='nearest')
def features(m):
 t,l,x,_=e.features(m);fl=b.flux(m)
 if not len(t):return t,l,np.empty((0,0),np.float32),fl
 q=np.asarray(t//10,int);z=np.clip(m.astype('f'),-25,18);band=z.reshape(len(z),8,10).mean(axis=-1);delta=np.diff(band,axis=0,prepend=band[:1]);v=_smooth(band,101);sd=np.sqrt(np.maximum(.0001,_smooth(band**2,101)-v**2));md=_smooth(abs(delta),101)
 span=maximum_filter1d(band,131,axis=0,mode='nearest')-minimum_filter1d(band,131,axis=0,mode='nearest')
 dmean=abs(delta).mean(1);rise=np.maximum(delta,0).mean(1);fall=np.maximum(-delta,0).mean(1)
 zmax=z.max(1); logflat=z.mean(1)-zmax-np.log(np.exp(z-zmax[:,None]).mean(1))
 fhi=maximum_filter1d(fl,9,mode='nearest');mx=_smooth(fl,121);st=_smooth(logflat,131);ststd=np.sqrt(np.maximum(.0001,_smooth(logflat**2,131)-st**2))
 features=np.column_stack([x,sd[q],md[q],span[q]/8.,(sd/(.08+md))[q]/5.,(_smooth(dmean,131))[q],(_smooth(rise,131))[q],(_smooth(fall,131))[q],st[q]/6.,ststd[q],(fl/(mx+.08))[q],(fhi/(mx+.08))[q],(fhi/(fl+.08))[q]]).astype('f')
 return t,l,np.clip(features,-6,6),fl
def custom_masks():
 rr,counts=prep.readsplit();rows={r['chart_sha256']:r for r in rr if r['split']=='train'};pa=json.loads((PREV/'all-report.json').read_text());th=json.loads((PREV/'threshold-frozen.json').read_text());ca=set(th['cal_groups']);fit={q['group'] for q in pa['cache'] if q['split']=='train'}-ca;audio={q['audio'] for q in pa['cache'] if q['split']=='train'}
 old=json.loads((PREV/'sample-coverage-audit.json').read_text());masks=C.defaultdict(list);audit=[]
 for s in old['train']['quarantined_refs']:
  if s['class']!='note_sample_only' or not 0<s['heads_explicitly_naming_sample']/s['heads']<.01:continue
  r=rows[s['chart']]
  if r['song_group'] not in fit or r['audio_sha256'] not in audio:continue
  pp=(prep.RAW/r['pack']).resolve();prep.check(pp.is_relative_to(prep.RAW),'pack outside corpus')
  with pp.open('rb') as f: prep.check(hashlib.file_digest(f,'sha256').hexdigest()==r['pack_sha256'],'wrong pack')
  with zipfile.ZipFile(pp) as z:raw=z.read(r['member']);prep.check(prep.sha(raw)==r['chart_sha256'],'wrong chart')
  prop,events,n,num,story=prep.parsechart(raw);prep.check(story==0 and n==s['heads'] and num==s['heads_explicitly_naming_sample'],'mask source changed')
  inhits=False;t0=[];sample=[]
  for ln in raw.decode('utf-8-sig').splitlines():
   x=ln.strip()
   if x.startswith('[') and x.endswith(']'):inhits=x=='[HitObjects]';continue
   if not inhits or not x or x.startswith('//'):continue
   a=x.split(',');ms=int(a[2]);tp=int(a[3]);h=a[5].split(':',1)[1] if tp&128 and len(a)>5 and ':' in a[5] else (a[5] if len(a)>5 else '')
   if len(h.split(':',4))==5 and h.split(':',4)[-1].strip():sample.append(ms)
   t0.append(ms)
  sample=np.unique(sample);removed=1200*len(sample)/max(1,np.ptp(t0));prep.check(len(sample)>0,'no explicit hits?')
  if removed>=.10:continue
  masks[(r['audio_sha256'],int(r['keys']))].append((np.array(events,dtype='int32'),sample));audit.append(dict(chart=r['chart_sha256'],group=r['song_group'],keys=int(r['keys']),heads=n,named_sample_heads=num,removed_duration_upper=removed,masked_note_tolerance_ms=600))
 prep.obj(HERE/'sparse-mask-audit.json',dict(added_fit_only=audit,groups=len({r['group'] for r in audit}),total_variants=len(audit),cache_new_audio=0))
 return masks
def prepdata(recs,masks):
 out=[]
 for a in recs:
  t,l,x,fl=features(a['mel']);sel=t<a['n']/24.;t,l,x=t[sel],l[sel],x[sel]
  if not len(t):continue
  aid=a['meta']['audio'];lens=set(a['refs'])|{k for aa,k in masks if aa==aid}
  q=np.clip((t//10).astype(int),0,len(fl)-1);cred=(maximum_filter1d(fl,5)[q]>np.quantile(fl,.65))
  for k in sorted(lens):
   rr=a['refs'].get(k,[]);y,weak=e.votes(t,rr,fl);den=np.full(len(t),len(rr),np.float32);y*=len(rr);weak*=len(rr)
   for events,custom in masks.get((aid,k),[]):
    # Skip the whole chart-specific contribution around explicit sample starts; also remove masked labels near their samples.
    mask=np.ones(len(t),bool);headOK=np.ones(len(events),bool)
    for ms in custom:
     mask&=abs(t-ms)>600;headOK&=abs(events-ms)>600
    if headOK.any():
     v,ww=e.votes(t,[events[headOK]],fl); y+=v*mask;weak+=ww*mask;den+=mask
   take=den>0
   if not take.any():continue
   y=y[take]/den[take];weak=weak[take]/den[take]
   # Real chart-selected weak accents protect the teacher, but no real non-selected music is labeled pure noise.
   w=np.where(y>0,1+.8*weak/np.maximum(y,.001),np.where(cred[take],.35,.70)).astype('f')
   out.append(dict(group=a['meta']['group'],aid=aid,keys=k,x=x[take],l=l[take],t=t[take],y=y,weak=weak,w=w,g=np.zeros(len(y),'f'),gw=(.04+1.4*y+1.2*weak).astype('f'),real=np.ones(len(y),'f'),refs=rr,flux=fl))
 return out
def synth_cases(seed,total):
 rng=np.random.default_rng(seed);N=9*24000
 for j in range(total):
  mode=j%4;n=rng.normal(size=N)
  if mode==1:
   s=np.fft.rfft(n);s/=np.sqrt(np.maximum(1,np.arange(len(s))));n=np.fft.irfft(s,n=N)
  if mode==2:n=_smooth(n,int(rng.choice([5,11,27,43])))
  if mode==3:n=np.zeros(N)
  n=n/max(np.std(n),.001);positive=((j//4)%2==1);n*=rng.uniform(.001,.075) if positive else rng.uniform(.01,.2);anchor=[]
  if positive:
   base_anchors=np.arange(450,8500,620);base_anchors+=rng.integers(-150,150,len(base_anchors))
   if j%3==1:base_anchors=np.unique(np.r_[base_anchors,base_anchors[::4]+rng.integers(40,81,len(base_anchors[::4]))])
   for ms in base_anchors:
    n0=int(rng.integers(36,481));hit=rng.normal(size=n0);hit=_smooth(hit,int(rng.choice([1,3,7,13])));hit/=max(.001,np.max(abs(hit)));hit*=np.hanning(n0)*rng.uniform(.12,.85);n[ms*24:ms*24+n0]+=hit;anchor.append(ms)
  pcm=np.round(np.clip(n,-.999,.999)*32767).astype('<i2');yield b.pcm_logmel(pcm,prep.DSP),np.array(anchor,'int32')
def synth_data(seed):
 ret=[]
 for i,(m,anchor) in enumerate(synth_cases(seed,40)):
  ts,l,x,fl=features(m)
  if not len(ts):continue
  y=np.zeros(len(ts),'f');gw=np.ones(len(ts),'f');g=np.ones(len(ts),'f')
  if len(anchor):
   near=np.min(abs(ts[:,None]-anchor[None,:]),axis=1);gw[near<250]=0.
   for at in anchor:
    j=np.argmin(abs(ts-at))
    if abs(ts[j]-at)<=60:y[j]=1;g[j]=0;gw[j]=3.
  # The only certain noise labels come from known non-music controls.
  for k in (4,6):ret.append(dict(keys=k,x=x,l=l,y=y,weak=y,w=np.where(y>0,2.,.6).astype('f'),g=g,gw=gw,real=np.zeros(len(y),'f')))
 return ret
class Net(nn.Module):
 def __init__(self,dim):
  super().__init__();self.a=nn.Linear(dim+1,32);self.norm=nn.LayerNorm(32);self.r=nn.Linear(32,1);self.g=nn.Linear(32,1)
  nn.init.zeros_(self.r.weight);nn.init.zeros_(self.r.bias)
 def forward(self,x,k):
  h=F.silu(self.norm(self.a(torch.cat([x,k[:,None]],dim=-1))));return .45*torch.tanh(self.r(h).squeeze(-1)),self.g(h).squeeze(-1)
def check_stop(start):
 return (HERE/'STOP').exists() or time.perf_counter()-start>=360 or not ensure_resources()
def fitseed(seed,ds,sy,n,START):
 torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);net=Net(n).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
 f=HERE/('seed-'+str(seed)+'.pt');ep0=0
 if f.exists():
  old=torch.load(f,weights_only=True,map_location='cuda');prep.check(old['input_width']==n and old['Csha']==e.Csum and old['seed']==seed,'checkpoint/model mismatch');net.load_state_dict(old['state']);opt.load_state_dict(old['optimizer']);ep0=old['epoch']
 groups=C.defaultdict(list)
 for a in ds:groups[a['group']].append(a)
 names=list(groups)
 for ep in range(ep0+1,1+EPOCHS):
  if check_stop(START):note('STOPPED before epoch',seed=seed,epoch_done=ep-1);return None
  rng=np.random.default_rng(seed*101+ep);metrics=[];net.train()
  for _ in range(STEPS):
   ss=C.defaultdict(list)
   for j in range(32):
    if j<8:a=sy[rng.integers(len(sy))]
    else:
     group=groups[names[rng.integers(len(names))]];a=group[rng.integers(len(group))]
    ix=rng.integers(len(a['y']),size=48)
    for k in ('x','l','y','weak','w','g','gw','real'):ss[k].append(a[k][ix])
    ss['k'].append(np.full(len(ix),a['keys']-5,'f'))
   t=lambda k:torch.as_tensor(np.concatenate(ss[k]),dtype=torch.float32,device='cuda')
   x,l,y,weak,w,g,gw,real,k=(t(s) for s in ('x','l','y','weak','w','g','gw','real','k'))
   delta,gl=net(x,k);out=l+delta
   # Distillation from the frozen C logits, particularly protecting true weak chart-selected events.
   loss_gate=(F.binary_cross_entropy_with_logits(gl,g,reduction='none')*gw).sum()/(gw.sum()+1e-6)
   loss_pref=(F.binary_cross_entropy_with_logits(out,y,reduction='none')*w).mean()
   kd=(real*delta.square()*(.5+2.*weak)).mean()
   protect=(real*weak*F.relu(-delta).square()).mean()
   loss=loss_gate+.35*loss_pref+.30*kd+.25*protect
   opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step();metrics.append([float(loss.detach()),float(loss_gate.detach()),float(kd.detach())])
  tmp=f.with_suffix('.tmp');torch.save(dict(state=net.state_dict(),optimizer=opt.state_dict(),epoch=ep,seed=seed,Csha=e.Csum,input_width=n),tmp);tmp.replace(f);s=gstat();note('epoch',seed=seed,epoch=ep,mean=list(map(float,np.mean(metrics,axis=0))),time_s=round(time.perf_counter()-START,2),**s)
  if (HERE/'STOP').exists() or s['temp_c']>=82 or time.perf_counter()-START>360:
   note('STOPPED after checkpoint',seed=seed,epoch_done=ep);return None
 return net.cpu().eval()
@torch.no_grad()
def modelout(models,x,k):
 if not len(x):return np.array([],dtype='f'),np.array([],dtype='f')
 xx=torch.as_tensor(x,dtype=torch.float32);kk=torch.full((len(x),),k-5,dtype=torch.float32)
 vals=[net(xx,kk) for net in models];r=torch.stack([q[0] for q in vals]).mean(0);g=torch.stack([q[1].sigmoid() for q in vals]).mean(0)
 return r.numpy(),g.numpy()
def score_parts(data,models):
 out=[]
 for a in data:
  r,g=modelout(models,a['x'],a['keys']);out.append(dict(a,r=r,prob_noise=g))
 return out
def policy_score(l,r,g,rs,cut):
 factor=np.clip((g-cut)/(1-cut),0,1)
 return expit(l+rs*r-4.*factor)
def pp(data,rs,cut):
 return [(a['group'],a['aid'],a['keys'],a['refs'],{'C':(a['t'],expit(a['l'])),'F':(a['t'],policy_score(a['l'],a['r'],a['prob_noise'],rs,cut))},a['flux']) for a in data]
def controlparts(models,final=False):
 result=[]
 for seed in ((77104,77105,77106) if final else (78704,78705,78706)):
  cases=b.noise(seed)
  if final:t=np.array([700,1430,2010,2630,3340,4150,4700,5380,6040,6830,7530,8170])
  else:t=np.arange(550,8500,680)+np.random.default_rng(seed).integers(-80,80,12)
  s=np.zeros(216000,'<i2')
  for j,ms in enumerate(t):
   ln=72 if final else 48+16*(j%4)
   s[ms*24:ms*24+ln]=np.round(19000*np.hanning(ln)).astype('<i2')
  cases.append(('impulses',b.pcm_logmel(s,prep.DSP)))
  for name,m in cases:
   ts,l,x,fl=features(m);keep=ts<9000;ts,l=ts[keep],l[keep];x=x[keep];ctrl={'case':f'{seed}/{name}','t':ts,'l':l,'refs':t if name=='impulses' else np.array([])}
   for k in (4,6):ctrl[str(k)]=modelout(models,x,k)
   result.append(ctrl)
 return result
def ctrlmetrics(ctrls,rs,cut):
 data={}
 for a in ctrls:
  rec={}
  for k in ('4','6'):
   r,g=a[k];p=a['t'][policy_score(a['l'],r,g,rs,cut)>=.45];ref=a['refs']
   if not len(ref):rec[k]=len(p);continue
   pi,ri=b.matching(p,ref,60);rec[k]=dict(predictions=len(p),match60=len(ri),match20=len(b.matching(p,ref,20)[1]),match30=len(b.matching(p,ref,30)[1]),median_offset60=float(np.median(p[pi]-ref[ri])) if len(pi) else None)
  data[a['case']]=rec
 return data
def aggregate_ctrl(c):
 noise={k:sum(x[k] for name,x in c.items() if not name.endswith('/impulses')) for k in ('4','6')}
 pulse=min(x[k]['match60'] for name,x in c.items() if name.endswith('/impulses') for k in ('4','6'))
 return noise,pulse
def choose_policy(cal,models):
 parts=score_parts(cal,models);ctrl=controlparts(models)
 teacher=pp(parts,0,.999999)
 c20=b.basic(teacher,'C',.45,20)['macro_song'];c30=b.basic(teacher,'C',.45,30)['macro_song'];cw=e.weakonly(teacher,'C',.45)
 options=[]
 for rs in (0.,.5,1.):
  for cut in (.60,.75,.90):
   pool=pp(parts,rs,cut);m20=b.basic(pool,'F',.45,20)['macro_song'];m30=b.basic(pool,'F',.45,30)['macro_song'];w=e.weakonly(pool,'F',.45);noise,pulse=aggregate_ctrl(ctrlmetrics(ctrl,rs,cut));gap=max(0.,c20['f1']-.002-m20['f1'],c30['f1']-.002-m30['f1'],c20['precision']-.01-m20['precision'],cw-.01-w,(10-pulse)/12.)
   options.append(dict(rs=rs,noise_cut=cut,f1_20=m20['f1'],f1_30=m30['f1'],precision=m20['precision'],weak_recall=w,noise=noise,worst_pulse60=pulse,gap=gap))
 obj= min(options,key=lambda a:(a['gap']>1e-12,a['gap'],sum(a['noise'].values()),-a['f1_20'],a['rs'],-a['noise_cut']))
 return obj,dict(C20=c20,C30=c30,Cweak=cw,options=options)
def main():
 rows,_=prep.readsplit();p=json.loads((PREV/'all-report.json').read_text());frozen=json.loads((PREV/'threshold-frozen.json').read_text());cal=set(frozen['cal_groups']);recs=p['cache'];trr=[a for a in recs if a['split']=='train' and a['group'] not in cal];car=[a for a in recs if a['split']=='train' and a['group'] in cal]
 expected=_private_digest('30_pilot_f_receipt_1');prep.check(e.Csum==expected,'wrong base C')
 checkgroups=lambda rr:len({r['group'] for r in rr});prep.check(checkgroups(trr)==110 and checkgroups(car)==12 and len({r['group'] for r in recs if r['split']=='validation'})==18,'split mismatch')
 torch.set_num_threads(1);torch.backends.cudnn.benchmark=False
 if (HERE/'F-RESULT.json').exists():print('Completed already; refusing repeat dev evaluation.');return
 masks=custom_masks();note('fit_prepare',groups=110,sparse_variants=sum(map(len,masks.values())),sealed_read=False)
 ds=[]
 for i,r in enumerate(trr):
  ds+=prepdata([b.readrec(r)],masks)
  if (i+1)%24==0:note('features',count=i+1)
 note('train_features_ready',tracks=len(ds),rows=sum(len(a['y']) for a in ds))
 sy=synth_data(781830);prep.check(len(sy)>0,'synthetic controls empty');prep.check(torch.cuda.is_available(),'no GPU')
 if not ensure_resources():return
 torch.cuda.set_per_process_memory_fraction(.15,0);note('starting_gpu',**gstat(),own_vram_limit_fraction=.15,params=sum(q.numel() for q in Net(ds[0]['x'].shape[1]).parameters()))
 start=time.perf_counter();models=[]
 for seed in SEEDS:
  net=fitseed(seed,ds,sy,ds[0]['x'].shape[1],start)
  if net is None: torch.cuda.empty_cache();return
  models.append(net)
 del ds,sy;import gc;gc.collect();torch.cuda.empty_cache();note('gpu_training_complete_released',**gstat(),seconds=round(time.perf_counter()-start,2),seeds=list(SEEDS))
 # Calibration and final scoring of small heads are entirely CPU.
 cad=[]
 for rr in car:cad+=prepdata([b.readrec(rr)],{})
 choice,calres=choose_policy(cad,models);rs=choice['rs'];cut=choice['noise_cut'];parts=score_parts(cad,models);seedCal=[]
 for seed,m in zip(SEEDS,models):
  sub=pp(score_parts(cad,[m]),rs,cut);seedCal.append(dict(seed=seed,score=b.basic(sub,'F',.45,20)['macro_song'],weak=e.weakonly(sub,'F',.45)))
 prep.obj(HERE/'policy-frozen.json',dict(chosen=choice,calibration=calres,seed_metrics=seedCal,c_threshold=.45,no_validation_used=True));note('policy_frozen',chosen=choice)
 val=[]
 for a in recs:
  if a['split']=='validation':val+=prepdata([b.readrec(a)],{})
 parts=score_parts(val,models);pool=pp(parts,rs,cut);score={str(t):{str(k or 'all'):b.basic(pool,'F',.45,t,k) for k in (None,4,6)} for t in (20,30)};diag=b.diag(pool,'F',.45)
 # Diagnostic only, not for model selection: same F residual with gate off.
 gateoff=pp(parts,rs,.999999999);off20=b.basic(gateoff,'F',.45,20)['macro_song']
 ctrl=ctrlmetrics(controlparts(models,True),rs,cut);noise,pulse=aggregate_ctrl(ctrl)
 Cresult=json.loads((PREV/'GPU-RESULT.json').read_text());Eresult=json.loads((EPREV/'E-RESULT.json').read_text())
 c20=Cresult['score']['C']['20']['all']['macro_song'];c30=Cresult['score']['C']['30']['all']['macro_song'];f20=score['20']['all']['macro_song'];f30=score['30']['all']['macro_song']
 # Same refs/score/time with prior C; detect a regression in metric contract itself before accepting.
 cc=b.basic(pool,'C',.45,20)['macro_song'];prep.check(abs(cc['f1']-c20['f1'])<1e-9,'C reference mismatch')
 gates=dict(f1_20_noninferior=f20['f1']>=c20['f1'],goal_f1_20_plus1pp=f20['f1']>=c20['f1']+.01,f1_30_noninferior=f30['f1']>=c30['f1'],weak_and_precision_floor=diag['weak_head_recall20']>=Cresult['diagnostics']['C']['weak_head_recall20']-.01 and f20['precision']>=c20['precision']-.01,noise_le_E=noise['4']<=13 and noise['6']<=31,pulses_recovered60_ge10=pulse>=10,median_offset=abs(diag['median_pred_minus_ref_ms'])<=10)
 intervention=C.Counter()
 for a in parts:
  cc=expit(a['l']);r=a['r'];g=a['prob_noise'];ff=policy_score(a['l'],r,g,rs,cut);xx=policy_score(a['l'],r,g,rs,.999999999)
  changed=(xx>=.45)&(ff<.45);intervention['gate_attenuated_peaks']+=int((g>cut).sum());intervention['gate_removed_above_threshold']+=int(changed.sum());intervention['gate_removed_chart_supported']+=int((changed&(a['y']>0)).sum());intervention['total_c_proposals']+=len(cc)
 ci={}
 for t in ('20','30'):
  aa=score[t]['all']['per_song_f1'];bb=Cresult['score']['C'][t]['all']['per_song_f1'];dd=np.array([aa[k]-bb[k] for k in sorted(aa)]);rng=np.random.default_rng(27122026);q=rng.choice(dd,size=(2000,len(dd)),replace=True).mean(1);ci[t]=dict(mean=float(dd.mean()),quantile95=np.quantile(q,[.025,.975]).tolist(),wins=int((dd>0).sum()),groups=len(dd))
 prep.obj(HERE/'F-RESULT.json',dict(policy=choice,score=score,diag=diag,controls=ctrl,noise=noise,pulse60_min=pulse,gates=gates,ci_vs_C=ci,gate_off_f1_20=off20,interventions=intervention,previous_results={'C20':c20,'D20':Cresult['score']['D']['20']['all']['macro_song'],'E20':Eresult['score']['20']['all']['macro_song']},blind=False,default_changed=False))
 note('complete',C20=c20,F20=f20,C30=c30,F30=f30,weak=diag['weak_head_recall20'],noise=noise,pulse=pulse,gate_off=off20,gate_int=dict(intervention),gates=gates)
if __name__=='__main__':main()
