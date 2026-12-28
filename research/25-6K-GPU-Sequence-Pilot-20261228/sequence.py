from pathlib import Path
import sys,os,json,hashlib,random,math,time,statistics
from collections import defaultdict,Counter
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
P=Path(__file__).resolve().parent
ROOT=P.parent
CPU=ROOT/'24-6K-Lane-LN-Pilot-20261228'
sys.path.insert(0,str(CPU))
from corpus import manifests,charts
from model import State,COL,BITS,BOUNDS,bucket
from evaluate import Profile
SEED=282617
BURN=16; CORE=96; BS=48; EPOCHS=12; H=96; NF=28
LMASK=np.asarray([[((i>>j)&1)!=0 for j in range(6)] for i in range(64)],dtype=np.bool_)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def writej(fn,obj):
 f=P/fn;tmp=f.with_suffix('.writing');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');tmp.replace(f)
def log(what,**v):
 print(json.dumps({'stage':what,**v},ensure_ascii=True),flush=True)
def setup():
 random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
 torch.set_num_threads(2);torch.backends.cudnn.benchmark=False
 torch.set_float32_matmul_precision('high')
def feat(st,t,bp):
 beat,ph=bp;dt=t-st.t if st.t is not None else 1e10
 if dt<=0:raise ValueError('non-increasing input')
 occ=st.occupied(t)
 f=[dt/(dt+140),dt/(dt+.5*beat),beat/(beat+450),float(ph==0),float(ph==1),float(ph==2),
    st.ln/max(1,st.n),st.left/max(1,st.n),st.n/72.,float(st.t is None)]
 for i in range(6):
  rem=max(0,st.ends[i]-t);age=t-st.last[i]
  f.extend([float(rem>0),rem/(rem+250),150/(max(0,age)+150)])
 return [st.p,st.p2,st.last_lmask],f,occ
class Net(nn.Module):
 def __init__(self):
  super().__init__();self.emb=nn.Embedding(64,20);self.inp=nn.Sequential(nn.Linear(60+NF,80),nn.LayerNorm(80),nn.SiLU())
  self.gru=nn.GRU(80,H,batch_first=True)
  self.out=nn.Sequential(nn.Linear(H+80,128),nn.LayerNorm(128),nn.SiLU())
  self.lane=nn.Linear(128,63);self.hd=nn.Sequential(nn.Linear(148,96),nn.SiLU(),nn.Linear(96,6*7))
  self.register_buffer('cols',torch.arange(1,64,dtype=torch.long))
 def enc(self,ids,f,h=None):
  z=self.inp(torch.cat((self.emb(ids).flatten(-2),f),-1));r,h=self.gru(z,h);return self.out(torch.cat((r,z),-1)),h
 def masklogits(self,o,occ):
  return self.lane(o).masked_fill((self.cols & occ.unsqueeze(-1))!=0,-10000.)
 def hold(self,o,chosen):
  a=self.hd(torch.cat((o,self.emb(chosen)),-1)).unflatten(-1,(6,7));return a[...,0],a[...,1:]
def prep(record):
 r,rows=record;n=len(rows)
 ids=np.zeros((n,3),np.int16);f=np.zeros((n,NF),np.float32);occ=np.zeros(n,np.int16);m=np.zeros(n,np.int16);dur=np.zeros((n,6),np.int32);b=np.zeros((n,6),np.int16)
 st=State()
 for i,(t,bp,notes) in enumerate(rows):
  ids[i],f[i],occ[i]=feat(st,t,bp)
  m[i]=sum(1<<j for j,x in notes)
  if occ[i]&m[i]:raise ValueError('source conflict')
  for j,x in notes:
   dur[i,j]=x;b[i,j]=bucket(x)
  st.advance(t,notes)
 return (r['song_group'],r['chart_sha256'],rows,{'id':ids,'f':f,'occ':occ,'m':m,'dur':dur,'bin':b})
def chunks(data):
 return [(i,start) for i,rec in enumerate(data) for start in range(0,len(rec[2]),CORE)]
def batch(data,batch_idx,dev):
 n=len(batch_idx);L=BURN+CORE
 lens={'id':(3,),'f':(NF,),'occ':(),'m':(),'dur':(6,),'bin':(6,)}
 arr={k:np.zeros((n,L)+sh,np.float32 if k=='f' else np.int64) for k,sh in lens.items()}
 arr['m'][:]=1;core=np.zeros((n,L),np.bool_)
 for j,(idx,s) in enumerate(batch_idx):
  raw=data[idx][3];a=max(0,s-BURN);b=min(len(raw['m']),s+CORE);l=b-a
  for k in arr:arr[k][j,:l]=raw[k][a:b]
  core[j,s-a:l]=True
 out={k:torch.from_numpy(v).to(dev) for k,v in arr.items()};out['core']=torch.from_numpy(core).to(dev);return out
def save_model(net,e,steps,reps):
 f=P/'candidate.pt';tmp=P/'candidate.tmp';torch.save({'schema':'6k-causal-gru-1','epoch':e,'steps':steps,'state':{k:v.detach().cpu().clone() for k,v in net.state_dict().items()},'duration_representatives_ms':reps,'seed':SEED},tmp);tmp.replace(f)
def losses(net,bt):
 o,_=net.enc(bt['id'],bt['f']);m=bt['m'];c=bt['core'];hlog,dlog=net.hold(o,m)
 lm=(m.unsqueeze(-1)&(1<<torch.arange(6,device=m.device)))!=0
 cm=lm&c.unsqueeze(-1);target=bt['dur']>0;dm=cm&target
 lane=F.cross_entropy(net.masklogits(o,bt['occ'])[c],m[c]-1)
 h=F.binary_cross_entropy_with_logits(hlog[cm],target[cm].float())
 d=F.cross_entropy(dlog[dm],bt['bin'][dm]) if dm.any() else dlog.sum()*0.
 return lane+.48*h+.25*d,lane,h,d
def coverage(data):
 return {'charts':len(data),'groups':len({x[0] for x in data}),'rows':sum(len(x[2]) for x in data),
 'heads':sum(int(np.sum(LMASK[x[3]['m']])) for x in data),'ln_heads':sum(int((x[3]['dur']>0).sum()) for x in data)}
def pack_reps(data):
 reps=[]
 for b in range(6):
  ds=[x[3]['dur'][(x[3]['bin']==b)&(x[3]['dur']>0)] for x in data];a=np.concatenate(ds);reps.append(int(np.median(a)) if len(a) else [80,185,370,750,1500,2500][b])
 return reps
def train():
 setup();dev=torch.device('cuda');test=torch.tensor([1.,2.,3.],device=dev,requires_grad=True);(test.square().sum()).backward();assert test.grad.cpu().tolist()==[2.,4.,6.]
 log('cuda',device=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda)
 sets=manifests();data=[]
 for r in charts(sets['train']):
  data.append(prep(r))
  if len(data)%64==0:log('parse_train',charts=len(data))
 ident=coverage(data);reps=pack_reps(data);idx=chunks(data);rng=random.Random(SEED)
 net=Net().to(dev);opt=torch.optim.AdamW(net.parameters(),lr=.0017,weight_decay=.004)
 log('start_training',**ident,chunks=len(idx),params=sum(p.numel() for p in net.parameters()))
 history=[];t0=time.monotonic();steps=0
 for e in range(1,EPOCHS+1):
  net.train();rng.shuffle(idx);s=np.zeros(4);tot=0
  for g in opt.param_groups:g['lr']=.00035+.00135*.5*(1+math.cos(math.pi*(e-1)/max(1,EPOCHS-1)))
  for a in range(0,len(idx),BS):
   vals=losses(net,batch(data,idx[a:a+BS],dev));opt.zero_grad(set_to_none=True);vals[0].backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.5);opt.step()
   s+=np.array([float(v.detach()) for v in vals]);tot+=1;steps+=1
   if steps==1 or steps%200==0:log('step',epoch=e,step=steps,lane_loss_nats=round(float(vals[1].detach()),4))
   if not np.isfinite(s).all():raise RuntimeError('nonfinite')
  save_model(net,e,steps,reps);rec={'epoch':e,'optimizer_steps':steps,'elapsed_seconds':round(time.monotonic()-t0,2),'mean_batch_loss_nats':(s/tot).tolist(),'peak_allocated_MiB':round(torch.cuda.max_memory_allocated()/2**20,2)}
  history.append(rec);log('epoch_saved',**rec)
  writej('training.json',{'device':torch.cuda.get_device_name(),'pytorch':torch.__version__,'cuda':torch.version.cuda,'parameters':sum(p.numel() for p in net.parameters()),'train':ident,'epochs':history,'duration_representatives_ms':reps,'source':'only frozen train .osu labels; no audio','model_sha256':sha(P/'candidate.pt')})
  if (P/'STOP').exists() or time.monotonic()-t0>660:break
 log('training_complete',steps=steps)
if __name__=='__main__':train()
