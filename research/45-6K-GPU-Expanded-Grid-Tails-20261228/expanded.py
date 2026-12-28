"""45: expand grid-tail two-arm comparison on explicitly frozen role sets; group-normalized training, no audio/holdout."""

# Private receipt values are intentionally not distributed.
import sys as _keylab_sys
from pathlib import Path as _keylab_Path
_keylab_sys.path.insert(0, str(_keylab_Path(__file__).resolve().parent.parent))
from local_receipts import digest as _private_digest
import sys,os,ctypes,time,math,random,json,hashlib,csv,io,bisect,subprocess
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import torch
import torch.nn.functional as F
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;P41=ROOT/'41-6K-GPU-Grid-Relative-Tails-20261228';P42=ROOT/'42-Late6K-Split-20261228'
sys.path.insert(0,str(P41));import grid_tails as gt
sys.path.insert(0,str(P42));import group_capped_sampling as sampling
from grid_tails import old,seq,DEV,ev
SEED=451228;EPOCHS=12;TRAIN=_private_digest('45_expanded_receipt_1');DEVELOPMENT=_private_digest('45_expanded_receipt_2')
SAMPLING=_private_digest('45_expanded_receipt_3')
KEYS=('song_group','pack_sha256','event_sha256','audio_sha256','chart_sha256')
def log(stage,**v):seq.log(stage,**v)
def write(n,o):
 p=HERE/n;t=p.with_suffix('.tmp');t.write_text(json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');t.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read42(role):
 assert role in ('train','development')
 p=P42/(role+'.csv');b=p.read_bytes();assert hashlib.sha256(b).hexdigest()==(TRAIN if role=='train' else DEVELOPMENT)
 rr=[r for r in csv.DictReader(io.StringIO(b.decode('utf-8-sig'))) if r['keys']=='6']
 assert (len(rr),len({r['song_group'] for r in rr}))==((568,93) if role=='train' else (136,22))
 assert all(r['role']==role and r['status']=='ordinary_candidate' and r['mode']=='3' and r['specialstyle']=='0' and not r['special_hint'] and not r['problem'] for r in rr)
 return rr
def disjoint(a,b):
 for k in KEYS:
  assert not {r[k] for r in a if r[k]}&{r[k] for r in b if r[k]},('identity crossover',k)
def health():
 r=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,temperature.gpu','--format=csv,noheader,nounits'],text=True,creationflags=0x08000000).strip().splitlines()[0]
 free,temp=map(float,r.split(','));log('gpu_health',free_MiB=free,temp_C=temp)
 if free<1100 or temp>=85 or time.monotonic()-T0>960:raise KeyboardInterrupt('resource/time boundary')
def stop():
 global LAST
 if time.monotonic()-LAST>10:LAST=time.monotonic();health()
 return (HERE/'STOP').exists()
RARE=('full_after','full_same_row_six_new_ln','full_release_head_within50ms','tail_rehead50','ln_duration100_200_rehead50','release_adjacent_pair_all_rehead50','release_stair_triplet','release_stair_triplet_all_rehead50','release_distinct_triplet_all_rehead50','high_ln_strict_active2_triple','mixed_and_tempo_cross_windows')
def rare_rows(rows):
 """Tags describe target training rows/windows only, not input features. Definitions mapped from 35/42.
 Tail staircase tags are associated with their actual LN-head target rows; complete 4s mixed/tempo-cross tags apply to rows in the window.
 """
 tags=[set() for _ in rows];lane=[[] for _ in range(6)];releases=defaultdict(list)
 for i,(t,bp,ns) in enumerate(rows):
  for c,n in ns:
   lane[c].append(t)
   if n:releases[t+n].append((c,i,n))
 def rehead(t,c):
  z=lane[c];j=bisect.bisect_left(z,t);return z[j]-t if j<len(z) else math.inf
 for t,items in releases.items():
  for c,i,n in items:
   if rehead(t,c)<=50:
    tags[i].add('tail_rehead50')
    if 100<=n<=200:tags[i].add('ln_duration100_200_rehead50')
 rr=sorted(releases.items())
 for i in range(1,len(rr)):
  def single(k):
   t,a=rr[k];return (t,a[0][0],a[0][1]) if len(a)==1 else None
  a,b=single(i),single(i-1)
  if a is None or b is None:continue
  gap=a[0]-b[0];step=a[1]-b[1]
  if 100<=gap<=200 and abs(step)==1 and all(rehead(v[0],v[1])<=50 for v in (a,b)):
   for v in (a,b):tags[v[2]].add('release_adjacent_pair_all_rehead50')
  if i<2:continue
  c=single(i-2)
  if c is None or not 100<=gap<=200 or not 100<=b[0]-c[0]<=200:continue
  if len({a[1],b[1],c[1]})==3:
   ok=all(rehead(v[0],v[1])<=50 for v in (a,b,c))
   if ok:
    for v in (a,b,c):tags[v[2]].add('release_distinct_triplet_all_rehead50')
   if step==b[1]-c[1] and abs(step)==1:
    for v in (a,b,c):
     tags[v[2]].add('release_stair_triplet')
     if ok:tags[v[2]].add('release_stair_triplet_all_rehead50')
 hn=[len(ns) for t,bp,ns in rows];ln=[sum(n>0 for _,n in ns) for _,_,ns in rows];ends=[-10**12]*6
 for i,(t,bp,ns) in enumerate(rows):
  active=sum(e>t for e in ends)
  if active+ln[i]==6:
   tags[i].add('full_after')
   if ln[i]==6:tags[i].add('full_same_row_six_new_ln')
   for c,n in ns:
    if n:ends[c]=t+n
   first=min(ends)
   if i+1<len(rows):
    nt,_,nxt=rows[i+1];assert nt>=first
    if nt-first<=50 and any(ends[c]==first for c,n in nxt):tags[i].add('full_release_head_within50ms')
  else:
   for c,n in ns:
    if n:ends[c]=t+n
  if i>=12 and i+3<len(rows) and ln[i-1]>0 and 2*sum(ln[i-12:i])>=sum(hn[i-12:i]) and not any(ln[i:i+4]) and rows[i+3][0]-t<=1000 and hn[i]==3 and active>=2:
   tags[i].add('high_ln_strict_active2_triple')
 start=rows[0][0];end=rows[-1][0];wins=defaultdict(list)
 for i,(t,bp,ns) in enumerate(rows):
  j=(t-start)//4000
  if start+(j+1)*4000<=end:wins[j].append(i)
 for ww in wins.values():
  dur=[n for i in ww for c,n in rows[i][2]];bpm={round(60000/rows[i][1][0],3) for i in ww}
  if len(bpm)>1 and any(0<n<250 for n in dur) and any(n>=500 for n in dur) and 0 in dur:
   for i in ww:tags[i].add('mixed_and_tempo_cross_windows')
 return tags
def prep_all(rr):
 out=[];tags={};lookup={}
 for z,(r,rows) in enumerate(old.charts(rr),1):
  key=r['chart_sha256'];out.append(gt.prep((r,rows)));tags[key]=rare_rows(rows);lookup[r['event_sha256']]=z-1
  if z%90==0:log('read_training',charts=z)
 return out,tags,lookup
def make_plans(data,metarows,tags,lookup):
 # Use 42's frozen SHA priority and group cap for BOTH old and new to avoid old multichart weight inflation.
 allmeta=[dict(r,role='train') for r in metarows];plans=[];union=set();rare_total=Counter()
 for e in range(1,EPOCHS+1):
  select=list(sampling.pick_charts(allmeta,e,key=6));gs=defaultdict(list)
  for r in select:
   assert r['keys']=='6';idx=lookup[r['event_sha256']];gs[r['song_group']].append((idx,r['event_sha256']))
  assert len(gs)==174
  per=[];total_rows=0;total_heads=0;total_ln=0;rare=Counter();nchart=0;seen=set()
  for g,rs in sorted(gs.items()):
   items=[];mapping={}
   for i,evsha in rs:
    x=data[i]
    for j,z in enumerate(tags[x[1]]):
     ident=f'{evsha}:{j}';mapping[ident]=(i,j);items.append((ident,z))
   q=sampling.cap_windows(items,e,g,6)
   by=defaultdict(list);counts=Counter()
   for v in q:
    i,j=mapping[v];by[i].append(j);counts.update(tags[data[i][1]][j])
   assert len(rs)<=4 and len(q)<=2048 and all(n<=32 for n in counts.values())
   sel={i:np.array(sorted(js),np.int64) for i,js in by.items()};ind=[];heads=0;ln=0;res=0
   for i,js in sel.items():
    raw=data[i][3];h=raw['m'][js];d=raw['dur'][js];heads+=int(seq.LMASK[h].sum());ln+=int((d>0).sum())
    cls=raw['rclass'][js][d>0];res+=int(((cls>=32)|(cls%2==0)).sum())
    ind.extend((i,int(s*gt.CORE)) for s in np.unique(js//gt.CORE))
    seen.add(i)
   rows=len(q);assert rows>0 and heads>0
   per.append((g,sel,ind,(rows,heads,ln,res)));total_rows+=rows;total_heads+=heads;total_ln+=ln;rare.update(counts);nchart+=len(sel)
  logs={'epoch':e,'groups':len(per),'charts_with_targets':nchart,'target_rows':total_rows,'target_heads':total_heads,'target_LN_heads':total_ln,'rare_target_labels':dict(rare)}
  plans.append((per,logs));rare_total.update(rare);union.update(seen);log('sample_plan',**logs)
 write('sampling.json',{'groups':174,'unique_charts_selected_across_epochs':len(union),'available':len(data),'all_epoch_rare_label_counts':dict(rare_total),'epochs':[z for _,z in plans]})
 return plans,union
def group_loss(net,bt,z):
 # Sums divided by each group's entire denominator, accumulated across chunk minibatches before one optimizer update.
 o,_=net.enc(bt['id'],bt['f'],bt['grid']);m=bt['m'];h,d,r=net.heads(o,m,bt['anchors']);c=bt['core'];v=net.lane_logits(o,bt['occ'])
 lm=(m.unsqueeze(-1)&(1<<torch.arange(6,device=DEV)))!=0;cm=lm&c.unsqueeze(-1);y=bt['dur']>0;dm=cm&y
 l=F.cross_entropy(v[c],m[c]-1,reduction='sum')/max(1,z[0]);hl=F.binary_cross_entropy_with_logits(h[cm],y[cm].float(),reduction='sum')/max(1,z[1])
 if dm.any():
  cls=(bt['rclass'] if net.arm=='relative' else bt['bin'])[dm];dd=F.cross_entropy(d[dm],cls,reduction='sum')/max(1,z[2])
  if net.arm=='relative':
   p0=r[dm].gather(-1,cls[:,None]).squeeze(-1);before=(cls<32)&(cls%2==0);fb=(cls>=32);ok=before|fb;p=torch.where(before,p0.sigmoid(),F.softplus(p0))
   rr=F.smooth_l1_loss(p[ok],bt['rres'][dm][ok],reduction='sum')/max(1,z[3]) if ok.any() else p.sum()*0.
  else:rr=dd*0.
 else:dd=d.sum()*0.;rr=dd
 return l+.48*hl+.25*dd+.15*rr,(l,hl,dd,rr)
def modelbatch(data,inds,sel):
 b=gt.minibatch(data,inds);L=gt.BURN+gt.CORE;c=np.zeros((len(inds),L),np.bool_)
 for j,(i,s) in enumerate(inds):
  raw=data[i][3];a=max(0,s-gt.BURN);end=min(len(raw['m']),s+gt.CORE);qq=sel[i];zz=qq[(qq>=s)&(qq<end)];c[j,zz-a]=True
 b['core']=ev.T(c,DEV);assert b['core'].any()
 return b
def save(n,net,e,steps,reps):
 p=HERE/(n+'.pt');t=p.with_suffix('.tmp');torch.save({'schema':'expanded-grid-tail-v1','arm':n,'epoch':e,'group_steps':steps,'abs_reps':reps,'state':{k:v.detach().cpu().clone() for k,v in net.state_dict().items()},'target_train_roles':['old81','42-train93']},t);t.replace(p)
def absolute_reps(data,plans):
 # Fit medians only from first epoch capped/sampled targets, respecting group balancing by each epoch1 group equally.
 # Weighted multiset per group LN count; avoid whole-song groups with many variants dominating representative absolute bins.
 values=[[] for _ in range(6)];ww=[[] for _ in range(6)]
 for g,sel,ind,z in plans[0][0]:
  ds=[[] for _ in range(6)]
  for i,js in sel.items():
   d=data[i][3]['dur'][js];cl=data[i][3]['bin'][js]
   for b in range(6):ds[b].extend(d[(d>0)&(cl==b)].tolist())
  for b in range(6):
   if ds[b]:values[b]+=ds[b];ww[b]+=[1/len(ds[b])]*len(ds[b])
 reps=[]
 for v,w,rep in zip(values,ww,[80,185,370,750,1500,2500]):
  if not v:reps.append(rep);continue
  x=np.argsort(v);a=np.asarray(v);b=np.asarray(w);c=np.cumsum(b[x]);reps.append(int(a[x[np.searchsorted(c,c[-1]/2)]]))
 return reps
def train(data,plans,arm,reps):
 # All 174 groups equally weighted: one averaged group-loss gradient/step per epoch, group order fixed across arms.
 torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED);net=gt.Net(arm).to(DEV);opt=torch.optim.AdamW(net.parameters(),lr=.0012,weight_decay=.004);rng=random.Random(SEED);hist=[];steps=0;t0=time.monotonic()
 for e,(p,summary) in enumerate(plans,1):
  net.train();o=list(p);rng.shuffle(o);s=np.zeros(4);steps_before=steps
  for q in opt.param_groups:q['lr']=.00028+.00092*.5*(1+math.cos(math.pi*(e-1)/(EPOCHS-1)))
  for g,sel,inds,z in o:
   opt.zero_grad(set_to_none=True);tot=np.zeros(4)
   for n in range(0,len(inds),48):
    bt=modelbatch(data,inds[n:n+48],sel);l,ss=group_loss(net,bt,z);l.backward();tot+=np.array([float(v.detach()) for v in ss])
   torch.nn.utils.clip_grad_norm_(net.parameters(),1.5);opt.step();steps+=1;s+=tot
   if steps%174==0 or steps%87==0:
    if stop():raise KeyboardInterrupt('STOP')
  assert steps-steps_before==174 and np.isfinite(s).all();save(arm,net,e,steps,reps)
  h={'epoch':e,'group_steps':steps,'seconds':round(time.monotonic()-t0,2),'mean_group_component_nats':(s/174).tolist()};hist.append(h);write(arm+'-training.json',hist);log('epoch_done',arm=arm,**h);health()
 return net.eval()
def summary(r,ref,k):
 q=r['rollout']['per_group'];t=ref['per_group'];return ev.fmean(abs(x[k]-t[g][k]) for g,x in q.items())
def main():
 global T0,LAST;T0=time.monotonic();LAST=0
 if os.name=='nt':ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
 seq.setup();torch.cuda.set_per_process_memory_fraction(.12);gt.stop=stop;health();assert sha(P42/'group_capped_sampling.py')==SAMPLING
 assert sha(P42/'development.csv')==DEVELOPMENT # hash only until both models frozen
 orig,excluded=old.split();added=read42('train');disjoint(orig,added);disjoint(excluded,added)
 metadata=orig+added;assert (len(metadata),len({x['song_group'] for x in metadata}))==(759,174)
 log('fit_manifest',old_charts=len(orig),old_groups=81,new_charts=len(added),new_groups=93)
 data,tags,lookup=prep_all(metadata);log('fit_decoded',**seq.coverage(data))
 plans,un=make_plans(data,metadata,tags,lookup);reps=absolute_reps(data,plans);log('abs_group_weighted_representatives',ms=reps)
 paths={}
 for arm in ('clock','relative'):
  net=train(data,plans,arm,reps);paths[arm]=sha(HERE/(arm+'.pt'));del net;torch.cuda.empty_cache()
 # Now dev manifest chart data accessed once, both checkpoints already frozen. No threshold search.
 dev=read42('development');disjoint(metadata,dev);disjoint(excluded,dev);val=[gt.prep(x) for x in old.charts(dev)];log('development_decoded',**seq.coverage(val))
 ref=old.pf_report(old.collect_profiles(val));out={'scope':'old81 +42 train93 only; 42 development 22 groups known coverage not independent; no prior dev27, ext57, sealed or newer raw data accessed','fit':seq.coverage(data),'development':seq.coverage(val),'reference':ref,'arms':{},'checkpoint_hashes':paths,'unique_charts_supervised':len(un),'duration_representatives_ms':reps}
 for arm in ('clock','relative'):
  ck=torch.load(HERE/(arm+'.pt'),map_location='cpu',weights_only=True);net=gt.Net(arm).to(DEV);net.load_state_dict(ck['state']);net.eval()
  a=gt.teacher(net,val,reps);b=gt.rollout(net,val,reps,'expanded-'+arm);out['arms'][arm]={'teacher':a,'teacher_macro':gt.macro(a),'rollout':b};write('partial-result.json',out);log('development_arm',arm=arm,teacher=gt.macro(a),rollout=b['macro'],counts=b['counts'],full=b['full_hold_counts'])
  del net;torch.cuda.empty_cache()
 err={}
 for a,q in out['arms'].items():err[a]={k:summary(q,ref,k) for k in ('ln_per_head','ln500_per_head','with_active_hold_per_grid_row','triple_per_emitted_row','fourplus_per_emitted_row','heads_per_grid','p95_peak_hand_in_preceding_1s','p95_heads_in_preceding_4s')}
 out['group_absolute_error']=err;p=out['arms']['clock'];q=out['arms']['relative'];pt=p['teacher_macro'];qt=q['teacher_macro']
 gate={'no_overlap_or_missing_rows':all(x['rollout']['counts']['rows']==ref['counts']['rows'] and x['rollout']['counts']['violations']==0 for x in (p,q)),
       'lane_delta_le_002':qt['lane_bits']<=pt['lane_bits']+.02,'Ln_delta_le_002':qt['LN_bits']<=pt['LN_bits']+.02,
       'tail_MAE_10pct_better':qt['tail_mae_ms']<=.9*pt['tail_mae_ms'],'occupancy_mismatch_not_worse':qt['true_LN_next_occupancy_mismatch']<=pt['true_LN_next_occupancy_mismatch'],
       'active_error_gain_2pp':err['clock']['with_active_hold_per_grid_row']-err['relative']['with_active_hold_per_grid_row']>=.02,
       'LN_error_no_worse_by_2pp':err['relative']['ln_per_head']-err['clock']['ln_per_head']<=.02,
       'triple_error_no_worse_by_1pp':err['relative']['triple_per_emitted_row']-err['clock']['triple_per_emitted_row']<=.01}
 out.update(gate=gate,warrants_independent_retest=all(gate.values()),deployment=False);write('result.json',out);log('done',gate=gate,total_s=round(time.monotonic()-T0,2),peak_allocated_MiB=round(torch.cuda.max_memory_allocated()/2**20,1));health()
if __name__=='__main__':main()
