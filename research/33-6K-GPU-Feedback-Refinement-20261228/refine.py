"""A single train-only compatible-history reweighting experiment; never reads external validation or holdout data."""

# Private receipt values are intentionally not distributed.
import sys as _keylab_sys
from pathlib import Path as _keylab_Path
_keylab_sys.path.insert(0, str(_keylab_Path(__file__).resolve().parent.parent))
from local_receipts import digest as _private_digest
from pathlib import Path
import sys,os,ctypes,math,time,random,json,hashlib,subprocess
from collections import Counter
HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'32-6K-GPU-Joint-Decoder-Pilot-20261228'
sys.path.insert(0,str(OLD))
import run_pilot as old
from run_pilot import seq,NET,DEV
import torch, numpy as np
import torch.nn.functional as F
BASE=_private_digest('33_refine_receipt_1')
REPORT=_private_digest('33_refine_receipt_2')
def write(name,x):
 f=HERE/name;t=f.with_suffix('.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');t.replace(f)
def log(s,**v):seq.log(s,**v)
def stop():return (HERE/'STOP').exists()
def check_gpu():
 cmd=['nvidia-smi','--query-gpu=memory.free,temperature.gpu','--format=csv,noheader,nounits']
 r=subprocess.check_output(cmd,text=True,creationflags=0x08000000).strip().splitlines()[0]
 mb,temp=map(float,r.split(','));log('gpu_health',free_MiB=mb,temp_C=temp)
 if mb<1100 or temp>=85:raise KeyboardInterrupt('GPU reserve/temperature limit')
 return mb,temp
def weights(data,pseudo):
 # All labels come from actual fit corpus. Evaluate support of complete target chord.
 # Strata only for loss reweighting (not an inference feature): width 1/2/3/4+, actual label tap/LN, recent teacher LN rate <.18, <.5, >=.5.
 counts=np.zeros((4,2,3),np.int64);ok=np.zeros_like(counts)
 for x,y in zip(data,pseudo):
  a=x[3];p=y[3];mask=seq.LMASK[a['m']];wid=np.minimum(mask.sum(-1),4)-1;l=np.digitize(a['f'][:,6],[.18,.5]);heads=(a['dur']>0).astype(int)
  wh,cc=np.nonzero(mask)
  ix=(wid[wh],heads[wh,cc],l[wh]);np.add.at(counts,ix,1)
  z=p['eligible'][wh];np.add.at(ok,tuple(v[z] for v in ix),1)
 # Stabilized propensity, cap=3; if zero support, remain unlabeled. Renormalize occupied strata.
 rate=float(ok.sum()/counts.sum());prop=(ok+2)/(counts+4)
 w=np.minimum(rate/prop,3.);norm=float((w*ok).sum()/ok.sum());w/=norm
 cap_report=float((rate/prop>3)[counts>0].sum())
 summ=[]
 for i in np.ndindex(counts.shape):
  if counts[i]:
   summ.append({'width':int(i[0]+1),'ln':bool(i[1]),'reference_recent_ln_bucket':int(i[2]),'heads':int(counts[i]),'labeled_heads':int(ok[i]),'coverage':float(ok[i]/counts[i]),'weight':float(w[i]) if ok[i] else None})
 for x,y in zip(data,pseudo):
  a=x[3];mask=seq.LMASK[a['m']];wid=np.minimum(mask.sum(-1),4)-1;ln=(a['dur']>0).astype(int);l=np.digitize(a['f'][:,6],[.18,.5])
  y[3]['weight']=w[wid[:,None],ln,l[:,None]].astype(np.float32)*mask
 return {'total_heads':int(counts.sum()),'compatible_heads':int(ok.sum()),'unlabeled_heads':int(counts.sum()-ok.sum()),'coverage':rate,'normalization':norm,'pre_normalization_cap':3,'capped_strata':int(cap_report),'strata':summ}
def aux_batch(pseudo,inds):
 bt,meta=old.minibatch(pseudo,None,inds,random.Random(0),0.)
 n=len(inds);L=seq.BURN+seq.CORE;we=np.zeros((n,L,6),np.float32);ok=np.zeros((n,L),np.bool_)
 for j,(i,s) in enumerate(inds):
  a=max(0,s-seq.BURN);b=min(len(pseudo[i][3]['m']),s+seq.CORE);l=b-a
  r=pseudo[i][3];ok[j,:l]=r['eligible'][a:b];we[j,:l]=r['weight'][a:b]
 bt['eligible']=torch.from_numpy(ok).to(DEV);bt['weight']=torch.from_numpy(we).to(DEV);return bt
def aux(net,bt):
 # Carried encoder/LN-conditioned mask embedding only guide the auxiliary head; no self-history gradients alter lane logits or shared features.
 with torch.no_grad():
  z,_=net.enc(bt['id'],bt['f']);e=net.emb(bt['m']);w=bt['weight'];active=(bt['m'].unsqueeze(-1)&(1<<torch.arange(6,device=DEV)))!=0
  active&=(bt['core']&bt['eligible']).unsqueeze(-1);positive=active & (bt['dur']>0)
 pred=net.hd(torch.cat((z.detach(),e.detach()),-1)).unflatten(-1,(6,7))
 h=pred[...,0];d=pred[...,1:]
 if not active.any():return pred.sum()*0.,0,0.
 hv=F.binary_cross_entropy_with_logits(h[active],(bt['dur'][active]>0).float(),reduction='none');wh=w[active];loss=(hv*wh).sum()/wh.sum()
 if positive.any():
  wd=w[positive];dv=F.cross_entropy(d[positive],bt['bin'][positive],reduction='none');loss=loss+.20*(dv*wd).sum()/wd.sum()
 return loss,int(active.sum()),float(wh.sum())
def save(net,e,steps,reps):
 f=HERE/'refine18.pt';tmp=f.with_suffix('.tmp');torch.save({'schema':'6k-weighted-LN-feedback-1','parent_sha256':BASE,'epoch':e,'stage_steps':steps,'state':{k:v.detach().cpu().clone() for k,v in net.state_dict().items()},'reps':reps},tmp);tmp.replace(f)
def train(net,data,pseudo,reps):
 optim=torch.optim.AdamW(net.parameters(),lr=.00048,weight_decay=.004);idx=seq.chunks(data);rng=random.Random(old.SEED+12);mix=random.Random(old.SEED+12+999)
 history=[];t0=time.monotonic();steps=0
 for e in range(1,7):
  net.train();rng.shuffle(idx);s=np.zeros(5);count=0;heads=0;sumw=0;aux_rows=0;aux_elig=0
  for g in optim.param_groups:g['lr']=.00048*(.30+.70*.5*(1+math.cos(math.pi*(e-1)/5)))
  for a in range(0,len(idx),seq.BS):
   inds=idx[a:a+seq.BS];bt,_=old.minibatch(data,None,inds,mix,0.)
   v=seq.losses(net,bt);chosen=[x for x in inds if mix.random()<.50]
   if chosen:
    b=aux_batch(pseudo,chosen);extra,n,w=aux(net,b);heads+=n;sumw+=w
    aux_rows+=int(b['core'].sum());aux_elig+=int((b['core']&b['eligible']).sum())
   else:extra=v[0]*0.
   # Preserve entire real-history teacher objective; auxiliary weight ~ a quarter of teacher LN BCE. All original rows supervised.
   loss=v[0]+.12*extra
   optim.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.5);optim.step()
   s+=np.array([float(z.detach()) for z in (*v,extra)]);count+=1;steps+=1
   assert np.isfinite(s).all()
  save(net,e+12,steps,reps)
  rr={'epoch':e+12,'steps':steps,'wall_s':time.monotonic()-t0,'losses_nats':(s/count).tolist(),
      'real_rows_supervised':sum(len(x[2]) for x in data),'aux_rows_requested':aux_rows,'aux_rows_labeled':aux_elig,'aux_rows_unlabeled':aux_rows-aux_elig,
      'aux_labeled_heads':heads,'sum_aux_head_weights':sumw}
  history.append(rr);write('training.json',history);log('epoch_saved',**rr)
  check_gpu()
  if stop():raise KeyboardInterrupt('STOP')
 return history
def paired(r,ref,oldv):
 out={}
 for k in ('ln_per_head','ln500_per_head','triple_per_emitted_row','fourplus_per_emitted_row','heads_per_grid','p95_peak_hand_in_preceding_1s'):
  x=ref['per_group'];a=oldv['per_group'];b=r['per_group']
  ma=[abs(a[g][k]-x[g][k]) for g in x];mb=[abs(b[g][k]-x[g][k]) for g in x]
  out[k]={'conditioned_teacher18_abs_error':float(np.mean(ma)),'refine18_abs_error':float(np.mean(mb)),'groups_improved':sum(v<u for u,v in zip(ma,mb))}
 return out
def main():
 if os.name=='nt':ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
 t0=time.monotonic();seq.setup();torch.cuda.set_per_process_memory_fraction(.12);check_gpu()
 # Internal-only 32 base weight and prior aggregate/per-group metrics; no heldout access.
 assert seq.sha(OLD/'base12.pt')==BASE and seq.sha(OLD/'diagnostic-results.json')==REPORT
 fit,diag=old.split();data=[seq.prep(x) for x in old.charts(fit)]
 ck=torch.load(OLD/'base12.pt',map_location='cpu',weights_only=True);net=NET().to(DEV);net.load_state_dict(ck['state']);reps=ck['reps']
 last_check=0.
 def monitor_roll():
  nonlocal last_check
  if time.monotonic()-last_check>8.:
   check_gpu();last_check=time.monotonic()
  return stop()
 old.stop=monitor_roll
 net.eval();tests=old.checks(net,reps);fit_profile,pseudo=old.roll(net,data,reps,True,collect=True,label='regenerate-fixed-fit-self-history')
 stats=weights(data,pseudo);stats['unlabeled_rows']=sum(int((~x[3]['eligible']).sum()) for x in pseudo);stats['total_rows']=sum(len(x[2]) for x in pseudo)
 write('compatibility.json',stats);log('compatibility',rows=stats['total_rows'],unlabeled_rows=stats['unlabeled_rows'],heads=stats['total_heads'],unlabeled_heads=stats['unlabeled_heads'],labeled_head_coverage=stats['coverage'])
 train(net,data,pseudo,reps);net.eval();check_gpu();diag_data=[seq.prep(x) for x in old.charts(diag)]
 # Scores only once, no tuning. Raw guard-ablation not repeated; fixed joint only.
 teach=old.tmetrics(net,diag_data,reps);log('teacher_score',macro=teach['macro']);roll,_=old.roll(net,diag_data,reps,True,label='refine18-joint')
 before=json.loads((OLD/'diagnostic-results.json').read_text(encoding='utf-8'))
 ref=before['reference'];base=before['variants']['teacher18'];pairs=paired(roll,ref,base['rollout']['joint']);a=teach['macro'];b=base['teacher']['macro']
 checks={'structure':roll['scheduler'].get('blocked',0)==0 and roll['counts']['violations']==0 and roll['counts']['grid']==roll['counts']['rows']==69508,
         'teacher_lane_delta_le_002':a['lane_bits']-b['lane_bits']<=.02,'teacher_ln_delta_le_002':a['hold_bits']-b['hold_bits']<=.02,
         'relative_ln_group_error_improves_ge_2pp':pairs['ln_per_head']['conditioned_teacher18_abs_error']-pairs['ln_per_head']['refine18_abs_error']>=.02,
         'triple_group_error_not_worse':pairs['triple_per_emitted_row']['refine18_abs_error']<=pairs['triple_per_emitted_row']['conditioned_teacher18_abs_error'],
         'head_total_not_lower_than_teacher_joint':roll['counts']['heads']>=base['rollout']['joint']['counts']['heads']}
 res={'scope':'pre-used 72 charts/27 internal diagnostic groups; no ext test; standalone fit-based auxiliary pilot','tests':tests,'candidate_sha256':seq.sha(HERE/'refine18.pt'),'teacher':teach,'joint':roll,'paired_vs_teacher18':pairs,
      'compatibility':{k:v for k,v in stats.items() if k!='strata'},'gate':checks,'warrant_independent_retest':all(checks.values()),'deployment':False}
 write('result.json',res);log('joint_result',rows=roll['counts']['rows'],heads=roll['counts']['heads'],ln=roll['macro']['ln_per_head'],long=roll['macro']['ln500_per_head'],triple=roll['macro']['triple_per_emitted_row'],six=roll['full_hold_counts']['six_after'],conditioned=roll['scheduler']['conditioned_rows'])
 log('gate',**checks,all_pass=all(checks.values()),elapsed_s=round(time.monotonic()-t0,2),peak_allocated_MiB=round(torch.cuda.max_memory_allocated()/2**20,1))
 check_gpu()
if __name__=='__main__':main()
