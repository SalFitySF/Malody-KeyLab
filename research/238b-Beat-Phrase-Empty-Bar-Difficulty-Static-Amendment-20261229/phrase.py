"""Numeric beat-clock and variable-count phrase prototype only; no actual sources."""
from fractions import Fraction
from bisect import bisect_right
from decimal import Decimal
import re
from dataclasses import dataclass
import math,os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='2'
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
TICKS=24;BEATS=4;WINDOW_BEATS=12;GRID=288;MODEL=96;HEADS=4;LAYERS=2;COUNT_BINS=98 # 0..96, >=97 overflow, auxiliary only
def need(v,m):
 if not v:raise ValueError(m)
def rat(v):
 # Exact decimal/rational identity. No float approximation of author tempo.
 if type(v)==int:return Fraction(v)
 if isinstance(v,Fraction):return v
 need(isinstance(v,str)and len(v)<=48,'explicit finite decimal/fraction string')
 if '/' in v:
  need(re.fullmatch(r'-?[0-9]{1,24}/[0-9]{1,24}',v)is not None,'bounded explicit fraction');q=Fraction(v)
 else:
  d=Decimal(v);need(d.is_finite()and len(d.as_tuple().digits)<=32 and abs(d.as_tuple().exponent)<=24 and (d==0 or -18<=d.adjusted()<=12),'bounded explicit decimal');q=Fraction(d)
 need(q.denominator.bit_length()<=128 and q.numerator.bit_length()<=128,'bounded clock rational')
 return q
@dataclass(frozen=True)
class Redline:
 ms: Fraction
 length: Fraction
class Clock:
 def __init__(self,points):
  z={}
  for t,l in points:
   t,l=rat(t),rat(l);need(l>0,'positive authored beat length')
   need(t not in z or z[t]==l,'conflicting same-time redline')
   z[t]=l
  need(z,'explicit redline metadata, no estimated BPM')
  self.ms=sorted(z);self.length=[z[t]for t in self.ms];self.beats=[Fraction(0)]
  for i in range(1,len(self.ms)):
   b=self.beats[-1]+(self.ms[i]-self.ms[i-1])/self.length[i-1];need(b>self.beats[-1]and b.denominator.bit_length()<=4096 and b.numerator.bit_length()<=4096,'monotonic exact accumulated beat clock')
   self.beats.append(b)
 def ti(self,t):return max(0,bisect_right(self.ms,rat(t))-1)
 def bi(self,b):return max(0,bisect_right(self.beats,rat(b))-1)
 def to_beat(self,t):
  t=rat(t);i=self.ti(t);return self.beats[i]+(t-self.ms[i])/self.length[i]
 def to_ms(self,b):
  b=rat(b);i=self.bi(b);return self.ms[i]+(b-self.beats[i])*self.length[i]
 def local_phase(self,t):
  t=rat(t);i=self.ti(t);b=(t-self.ms[i])/self.length[i];return b-math.floor(b)
 def bpm(self,t):return Fraction(60000,1)/self.length[self.ti(t)]
 def bar(self,t):return math.floor(self.to_beat(t)/BEATS)
 def phrase_grid(self,bar):
  left=Fraction(bar*BEATS-BEATS);return [self.to_ms(left+Fraction(j,TICKS))for j in range(GRID)]
 def bounds(self,bar):return self.to_ms(Fraction(bar*BEATS)),self.to_ms(Fraction((bar+1)*BEATS))
 def candidate(self,t,bar):
  t=rat(t);b=self.to_beat(t);begin=Fraction(bar*BEATS);need(begin<=b<begin+BEATS,'candidate belongs to exact half-open phrase')
  tick_exact=(b-(begin-BEATS))*TICKS;tick=math.floor(tick_exact)
  need(BEATS*TICKS<=tick<2*BEATS*TICKS,'current context tick range')
  return dict(t_ms=t,beat=b,tick=tick,residual=tick_exact-tick,local_phase=self.local_phase(t),bpm=self.bpm(t))
def phrase_candidates(clock,bar,rows):
 # ids label hypotheses, not musical notes. Strict original ms and stable
 # id order. Independent candidates may share a feature tick.
 v=[(rat(t),int(i))for i,t in rows if clock.bar(rat(t))==bar];v.sort()
 need(len({i for t,i in v})==len(v) and all(v[i][0]<v[i+1][0]for i in range(len(v)-1)),'candidate IDs and actual onset clocks unique; same tick allowed')
 return [dict(id=i,**clock.candidate(t,bar))for t,i in v]
def match(t,ref,tol=20):
 i=j=0;z=[]
 while i<len(t)and j<len(ref):
  if t[i]<ref[j]-tol:i+=1
  elif ref[j]<t[i]-tol:j+=1
  else:z.append((i,j));i+=1;j+=1
 return z
def target(clock,bar,candidates,reference):
 # Reference author edition selection, not physical onset truth.
 t=[x['t_ms']for x in candidates];begin,end=clock.bounds(bar);ref=sorted({rat(v)for v in reference if begin<=rat(v)<end})
 if not len(ref):return dict(tokens=['REST'],known=0,matched=0,complete=True,unknown_missing=False)
 z=match(t,ref);need(len(z)<=len(ref),'one to one only')
 if len(z)!=len(ref):
  # Never teach a false REST/STOP because candidate proposal missed a
  # real editorial head. Partial known positive may be reported separately.
  return dict(tokens=None,known=len(ref),matched=len(z),complete=False,unknown_missing=True,partial_ids=[candidates[i]['id']for i,j in z])
 return dict(tokens=[candidates[i]['id']for i,j in z]+['STOP'],known=len(ref),matched=len(z),complete=True,unknown_missing=False)
def global_targets(clock,rows,reference,duration_ms):
 """Whole-song ordered assignment before phrase ownership.
 Cross-boundary ±20ms matches assigned by exact candidate time, no shift.
 Unmatched author reference bars UNKNOWN, not false REST/STOP.
 """
 z=sorted((rat(t),int(i))for i,t in rows);need(len({i for t,i in z})==len(z)and all(z[j][0]<z[j+1][0]for j in range(len(z)-1)),'unique original onsets')
 duration=rat(duration_ms);need(duration>0,'physical audio duration required');ref=sorted({rat(v)for v in reference});need(all(0<=t<duration for t,i in z)and all(0<=t<duration for t in ref),'all original candidates/references in physical clock');mat=match([t for t,i in z],ref);used={j for i,j in mat};picks={};miss={};cross=0
 for i,j in mat:
  t,ident=z[i];b=clock.bar(t);picks.setdefault(b,[]).append(ident);cross+=int(b!=clock.bar(ref[j]))
 for j,t in enumerate(ref):
  if j not in used:miss[clock.bar(t)]=miss.get(clock.bar(t),0)+1
 first=clock.bar(0);last=math.ceil(clock.to_beat(duration)/BEATS)-1;need(first<=last and last-first<100000,'bounded all physical bars');all_bars=range(first,last+1);out={}
 for b in sorted(all_bars):
  ids=picks.get(b,[]);n=miss.get(b,0)
  out[b]=dict(tokens=None if n else ids+['STOP']if ids else ['REST'],matched=len(ids),missing=n,unknown_missing=bool(n),complete=not n)
 return out,dict(matched=len(mat),reference=len(ref),missing=len(ref)-len(mat),cross_boundary_matches=cross)
def to_slots(candidates,tokens):
 if tokens is None:return None
 ids={v['id']:i for i,v in enumerate(candidates)};need(len(ids)==len(candidates),'unique IDs')
 return [t if isinstance(t,str)else ids[t]for t in tokens]
def positive_consensus(target_ids,other_editions,target_rank=None):
 # Same-audio/key identity verified separately. Unknown ranks provide
 # no ordered consensus; missing lower-rank event never negative.
 if target_rank is None:return {i:1. for i in target_ids}
 valid=[set(v['positive_ids'])for v in other_editions if v.get('rank')is not None]
 if not valid:return {i:1. for i in target_ids}
 return {i:1.+.25*sum(i in v for v in valid)/len(valid)for i in target_ids}
def hold_membership(clock,head,end):
 # No tail/head movement across a redline/phrase. Native hold geometry is
 # retained verbatim; only phase metadata attaches to each boundary.
 h,e=rat(head),rat(end);need(e>h,'positive hold time')
 return dict(head=h,end=e,head_bar=clock.bar(h),tail_bar=clock.bar(e),head_phase=clock.local_phase(h),tail_phase=clock.local_phase(e))
# Audio-grid numerical feature construction. Real mel/candidate source
# custody not part of this static trial; fixed sample clock 10ms.
def grid_features(clock,bar,mel,C,duration_ms):
 m=np.asarray(mel,np.float32);C=np.asarray(C,np.float32);need(m.ndim==2 and m.shape[1]==80 and C.shape==(len(m),)and np.isfinite(m).all()and np.isfinite(C).all(),'lawful audio-only frame arrays')
 times=clock.phrase_grid(bar);flt=np.array([float(t)for t in times],np.float64);valid=(flt>=0)&(flt<float(duration_ms));q=np.clip(flt/10,0,len(m)-1);lo=np.floor(q).astype(int);hi=np.minimum(len(m)-1,lo+1);w=(q-lo).astype(np.float32)
 x=m[lo]*(1-w[:,None])+m[hi]*w[:,None];prob=C[lo]*(1-w)+C[hi]*w
 b=x.reshape(GRID,8,10).mean(2);d=np.maximum(0,b-np.r_[b[:1],b[:-1]])
 # Four continuous unlabeled acoustic evidence groups: low rhythmic,
 # mid/high positive change, sustained changed spectrum, novelty.
 energy=b.mean(1);harm=np.mean(abs(b-np.r_[b[:1].repeat(4,axis=0),b[:-4]]),axis=1)
 groups=np.stack((d[:,:2].mean(1),d[:,2:].mean(1),harm,np.linalg.norm(d,axis=1)/np.sqrt(8)),1)
 phases=np.array([float(clock.local_phase(t))for t in times]);glob=np.arange(GRID)/TICKS
 tempo=np.log(np.array([float(clock.bpm(t))for t in times])/120)
 # Similar-phrase evidence from current/past AUDIO only, not targets.
 sim=np.zeros(GRID,np.float32);sim[96:]=np.sum(x[96:]*x[:-96],axis=1)/np.maximum(1e-8,np.linalg.norm(x[96:],axis=1)*np.linalg.norm(x[:-96],axis=1));sim[96:]*=(valid[96:]&valid[:-96])
 g=np.c_[x,d,groups,prob,np.sin(2*np.pi*phases),np.cos(2*np.pi*phases),np.sin(2*np.pi*glob/BEATS),np.cos(2*np.pi*glob/BEATS),tempo,sim].astype(np.float32)
 need(g.shape==(GRID,99)and np.isfinite(g).all(),'exact grid feature dimension')
 g[~valid]=0;return g,valid
def candidate_features(candidates,prob,groups,bar,valid=None):
 need(len(prob)==len(candidates)and np.asarray(groups).shape==(len(candidates),4),'same fixed candidates')
 a=[];idx=[]
 for c,p,g in zip(candidates,prob,groups):
  ph=float(c['local_phase']);a.append([p,math.sin(2*math.pi*ph),math.cos(2*math.pi*ph),float(c['residual']),float(c['beat']-bar*BEATS)/BEATS,math.log(float(c['bpm'])/120),*g]);tick=c['tick']
  if valid is not None and not valid[tick]:
   legal=[j for j in (tick-1,tick+1)if 96<=j<192 and valid[j]];need(legal,'no current physical context for candidate');tick=legal[0]
  idx.append(tick)
 return np.asarray(a,np.float32).reshape(-1,10),np.asarray(idx,np.int64)
class PhraseNet(nn.Module):
 def __init__(self):
  super().__init__();self.grid=nn.Linear(99,MODEL);self.position=nn.Parameter(torch.zeros(GRID,MODEL))
  lay=nn.TransformerEncoderLayer(MODEL,HEADS,dim_feedforward=192,dropout=0.,batch_first=True,norm_first=True)
  self.encoder=nn.TransformerEncoder(lay,LAYERS,enable_nested_tensor=False);self.command=nn.Linear(2,MODEL);self.modulate=nn.Linear(MODEL,4)
  self.cand=nn.Linear(MODEL+10,MODEL);self.init=nn.Linear(MODEL,MODEL)
  self.query=nn.Linear(MODEL,MODEL);self.end=nn.Linear(MODEL,2) # REST, STOP
  self.state=nn.GRUCell(MODEL,MODEL);self.count=nn.Linear(MODEL,COUNT_BINS)
 def encode(self,g,valid,cf,idx,command=None):
  need(g.shape==(GRID,99)and valid.shape==(GRID,)and cf.ndim==2 and cf.shape[1]==10 and idx.shape==(len(cf),),'fixed input shapes')
  need(bool(valid.any()),'at least one physical audio-grid frame')
  need(not len(idx)or bool(((idx>=96)&(idx<192)&valid[idx]).all()),'current phrase valid original candidate')
  if command is None:command=g.new_zeros(2)
  need(command.shape==(2,)and bool(torch.isfinite(command).all())and float(command[1]) in (0.,1.)and 0<=float(command[0])<=1 and (float(command[1])==1. or float(command[0])==0.),'explicit external difficulty rank+known mask only')
  x=self.encoder((self.grid(g)+self.position+self.command(command))[None],src_key_padding_mask=(~valid)[None])[0]
  cm=valid.clone();cm[:96]=False;cm[192:]=False
  pooled=x[cm].mean(0)if bool(cm.any())else x[valid].mean(0)
  # Four continuous acoustic evidence groups, soft modulator only.
  if len(cf):
   c=torch.cat((cf[:,:6],cf[:,6:]*torch.sigmoid(self.modulate(pooled))),dim=1)
   h=self.cand(torch.cat((x[idx],c),dim=1))
  else:h=x.new_empty((0,MODEL))
  return h,torch.tanh(self.init(pooled)),self.count(pooled)
 def logits(self,h,state,last):
  n=len(h);scores=(h@self.query(state))/math.sqrt(MODEL);end=self.end(state);z=torch.cat((scores,end))
  invalid=torch.zeros(n+2,dtype=torch.bool,device=z.device);invalid[:max(0,last+1)]=True
  # REST valid only while no candidates chosen. STOP valid only after one
  # chosen. Both are phrase-level, never truncate the rest of the song.
  invalid[n]=last>=0;invalid[n+1]=last<0
  return z.masked_fill(invalid,-torch.inf)
 def teacher(self,g,valid,cf,idx,targets,weights=None,command=None):
  h,st,count=self.encode(g,valid,cf,idx,command);n=len(h);last=-1;loss=[]
  need(targets is not None and len(targets)>0,'missing candidates are UNKNOWN, no false REST supervision')
  for j,t in enumerate(targets):
   p=n if t=='REST'else n+1 if t=='STOP'else int(t)
   z=self.logits(h,st,last);need(0<=p<len(z)and bool(torch.isfinite(z[p])),'legal ordered pointer/terminal target')
   weight=1. if weights is None or isinstance(t,str)else float(weights.get(t,1.))
   loss.append(F.cross_entropy(z[None],torch.tensor([p],device=z.device))*weight)
   if p<n:last=p;st=self.state(h[p],st)
   else:need(j==len(targets)-1,'terminal last')
  need(targets[-1]in ('REST','STOP'),'complete phrase terminal')
  ntrue=sum(not isinstance(t,str)for t in targets);ct=min(ntrue,COUNT_BINS-1)
  return torch.stack(loss).mean()+.15*F.cross_entropy(count[None],torch.tensor([ct],device=count.device))
 @torch.no_grad()
 def greedy(self,g,valid,cf,idx,command=None):
  h,st,count=self.encode(g,valid,cf,idx,command);n=len(h);last=-1;z=[]
  for _ in range(n+1): # no fixed event count; all candidates permitted
   p=int(torch.argmax(self.logits(h,st,last)))
   if p==n:return z+['REST']
   if p==n+1:return z+['STOP']
   z.append(p);last=p;st=self.state(h[p],st)
  raise ValueError('ordered pointer must terminate')
