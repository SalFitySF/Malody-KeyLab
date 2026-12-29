"""Factorized phrase decision static numeric prototype. No real cache/labels/weights."""
import os,sys,math
from pathlib import Path
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='2'
import torch
from torch.nn import functional as F
from torch import nn
R=Path(__file__).resolve().parent.parent;P=R/'238b-Beat-Phrase-Empty-Bar-Difficulty-Static-Amendment-20261229';sys.path.insert(0,str(P));import phrase as p;sys.path.pop(0)
def need(v,s):
 if not v:raise ValueError(s)
def sample_weights(kinds,full_nonempty,full_rest,partial_total=.25):
 # Native complete only class prior. Every mother step total weight=1.
 # Deliberate rest sampling corrected to actual observed complete prior;
 # censored partial contribution independent and capped.
 n,r=int(full_nonempty),int(full_rest);need(n>0 and r>=0 and 0<=partial_total<1,'known complete native activity prior')
 counts={v:kinds.count(v)for v in ('complete','rest','partial')};need(sum(counts.values())==len(kinds)and counts['complete']>=1 and counts['partial']<=1,'valid fixed sampled groups')
 need((r>0)==(counts['rest']>0),'complete native REST prior represented if present')
 pt=partial_total if counts['partial'] else 0.;avail=1-pt
 target={'complete':avail*n/(n+r),'rest':avail*r/(n+r),'partial':pt}
 w=[target[v]/counts[v]for v in kinds]
 need(abs(sum(w)-1)<1e-7,'exact mother total')
 return w
def pos_subsequence(scores,ids):
 # Only known matched positives, unknown direct logits excluded.
 need(ids and all(ids[i]<ids[i+1]for i in range(len(ids)-1)),'ordered positive suffix')
 v=scores[torch.as_tensor(ids,device=scores.device,dtype=torch.long)]
 return -torch.log_softmax(v,dim=0)[0]+.25*F.softplus(-v[0])
def bce(s,y):return F.binary_cross_entropy_with_logits(s,torch.as_tensor(float(y),device=s.device,dtype=s.dtype))
class Factorized(p.PhraseNet):
 """No added parameters: old two-logit end head = active, continue.
 Conditional selection excludes terminal logits. No mandatory quota."""
 def actions(self,h,state,last):
  raw=h@self.query(state)/math.sqrt(self.query.out_features)
  if last>=0:raw=raw.masked_fill(torch.arange(len(h),device=h.device)<=last,-torch.inf)
  return raw
 def complete_teacher(self,g,valid,cf,idx,targets,command=None):
  h,st,count=self.encode(g,valid,cf,idx,command);n=len(h)
  need(targets and targets[-1]in ('REST','STOP'),'complete only terminal')
  active=targets[-1]=='STOP';aloss=bce(self.end(st)[0],active)
  if not active:
   need(targets==['REST'],'native empty only')
   return aloss+.15*F.cross_entropy(count[None],torch.tensor([0],device=g.device))
  ids=targets[:-1];need(ids and all(isinstance(i,int)and 0<=i<n for i in ids)and all(ids[i]<ids[i+1]for i in range(len(ids)-1)),'valid full ordered candidates')
  last=-1;choice=[];cont=[]
  for j,i in enumerate(ids):
   logits=self.actions(h,st,last);choice.append(F.cross_entropy(logits[None],torch.tensor([i],device=g.device)));st=self.state(h[i],st);last=i
   cont.append(bce(self.end(st)[1],j+1<len(ids)))
  ct=min(len(ids),p.COUNT_BINS-1);return aloss+torch.stack(choice).mean()+torch.stack(cont).mean()+.15*F.cross_entropy(count[None],torch.tensor([ct],device=g.device))
 def partial_teacher(self,g,valid,cf,idx,ids,command=None):
  h,st,count=self.encode(g,valid,cf,idx,command);n=len(h)
  need(ids and all(isinstance(i,int)and 0<=i<n for i in ids)and all(ids[i]<ids[i+1]for i in range(len(ids)-1)),'known positive IDs only, no count/REST/STOP')
  active=bce(self.end(st)[0],1);pos=[];cp=[]
  for j,i in enumerate(ids):
   raw=h@self.query(st)/math.sqrt(self.query.out_features);pos.append(pos_subsequence(raw,ids[j:]));st=self.state(h[i],st)
   # Known later matched positive proves a continuation opportunity
   # in the censored subsequence, NOT the exact next event; no negative
   # terminal label after last known item.
   if j+1<len(ids):cp.append(bce(self.end(st)[1],1))
  return active+torch.stack(pos).mean()+(torch.stack(cp).mean()if cp else active.new_zeros(()))
 @torch.no_grad()
 def natural_from(self,h,state,threshold=.5):
  need(0<threshold<1,'fixed probability threshold')
  # threshold .5 is default, never post-score retuning. No candidates
  # still explicit editorial candidate-pool rest, not acoustic silence.
  if not len(h)or torch.sigmoid(self.end(state)[0])<threshold:return ['REST']
  last=-1;z=[];st=state
  for j in range(len(h)):
   i=int(torch.argmax(self.actions(h,st,last)));need(i>last,'strict ordered pointer')
   z.append(i);last=i;st=self.state(h[i],st)
   if last==len(h)-1 or torch.sigmoid(self.end(st)[1])<threshold:return z+['STOP']
  return z+['STOP']
class Joint(p.PhraseNet):
 """Original-style comparator with corrected same mother sampling."""
 def complete_teacher(self,g,valid,cf,idx,targets,command=None):return self.teacher(g,valid,cf,idx,targets,command=command)
 def partial_teacher(self,g,valid,cf,idx,ids,command=None):
  h,st,count=self.encode(g,valid,cf,idx,command);need(ids and all(isinstance(i,int)and 0<=i<len(h)for i in ids)and all(ids[i]<ids[i+1]for i in range(len(ids)-1)),'known positive indices only')
  loss=[]
  for j,i in enumerate(ids):
   raw=h@self.query(st)/math.sqrt(self.query.out_features);loss.append(pos_subsequence(raw,ids[j:]));st=self.state(h[i],st)
  return torch.stack(loss).mean()
 @torch.no_grad()
 def natural_from(self,h,state,threshold=.5):
  need(threshold==.5,'joint original logits default no bias')
  n=len(h);st=state;last=-1;z=[]
  for _ in range(n+1):
   i=int(torch.argmax(self.logits(h,st,last)))
   if i==n:return z+['REST']
   if i==n+1:return z+['STOP']
   need(i>last,'ordered');z.append(i);last=i;st=self.state(h[i],st)
  raise ValueError('must terminate')
