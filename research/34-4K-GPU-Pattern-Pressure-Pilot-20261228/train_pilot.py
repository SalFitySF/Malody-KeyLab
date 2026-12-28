"""Research 4K pilot: one task (causal next-row mask), paired training, train-only grouped diagnostics.
No audio extraction, no sealed/validation reads, no renderer. Python 3.10+ NumPy + Torch CUDA."""

# Private receipt values are intentionally not distributed.
import sys as _keylab_sys
from pathlib import Path as _keylab_Path
_keylab_sys.path.insert(0, str(_keylab_Path(__file__).resolve().parent.parent))
from local_receipts import digest as _private_digest
import os
os.environ['OMP_NUM_THREADS']='2';os.environ['MKL_NUM_THREADS']='2'
import argparse,bisect,csv,ctypes,hashlib,io,itertools,json,math,random,subprocess,time,zipfile
from collections import Counter,defaultdict,deque
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
D=Path(__file__).resolve().parent; ROOT=D.parent
SHA=_private_digest('34_train_pilot_receipt_1')
SEED=281219;EPOCHS=8;BS=2048;LIMIT=.20;DEV='cuda';BASE=8;DIM=33
OPTIONS=np.arange(1,16);BITS=((OPTIONS[:,None]>>np.arange(4))&1);WIDTH=BITS.sum(1)
LEFT=BITS[:,:2].sum(1);RIGHT=BITS[:,2:].sum(1)
FLAG_NAMES=['threeplus','four','repeat_pair_window50_180','left_only','right_only','samehand_1s12plus','dense4s64plus','speed_spread_step','speed_ladder_complete','LN_partner_press']
WATCH=[];T0=time.perf_counter()
def sha(b):return hashlib.sha256(b).hexdigest()
def log(stage,**kw):
    o=dict(stage=stage,seconds=round(time.perf_counter()-T0,2),**kw)
    print(json.dumps(o,ensure_ascii=True),flush=True)
def write(name,obj):
    with (D/name).open('x',encoding='utf-8') as f:json.dump(obj,f,indent=2,allow_nan=False)
def guard(tag):
    a=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,memory.free,memory.used,temperature.gpu','--format=csv,noheader,nounits'],text=True).strip().splitlines()[0].split(',')
    rec=dict(stage=tag,name=a[0].strip(),total_MiB=float(a[1]),free_MiB=float(a[2]),used_MiB=float(a[3]),temp_C=float(a[4]))
    if rec['free_MiB']<1200 or rec['temp_C']>=85 or (D/'STOP').exists():raise RuntimeError('resource or stop guard: '+str(rec))
    if torch.cuda.is_initialized():rec['torch_reserved_MiB']=torch.cuda.memory_reserved()/2**20;rec['torch_peak_allocated_MiB']=torch.cuda.max_memory_allocated()/2**20
    WATCH.append(rec);log('gpu_watch',**{k:v for k,v in rec.items() if k!='stage'},check=tag)
def partition():
    b=(ROOT/'23-Evening-Split-20261228'/'train.csv').read_bytes()
    if sha(b)!=SHA:raise RuntimeError('changed frozen manifest')
    m=[r for r in csv.DictReader(io.StringIO(b.decode('utf-8-sig'))) if (r['status'],r['mode'],r['keys'],r['specialstyle'])==('ordinary_candidate','3','4','0')]
    assert len(m)==394 and len({r['song_group'] for r in m})==100
    assert all(r['split']=='train' and not r['problem'] and not r['special_hint'] for r in m)
    assert len({r['chart_sha256'] for r in m})==len(m)
    gs=sorted({r['song_group']for r in m},key=lambda k:sha(('pressure4k-v1-internal:'+k).encode()))
    test=set(gs[:25]);a=[r for r in m if r['song_group']not in test];b=[r for r in m if r['song_group']in test]
    for k in ('song_group','pack_sha256','chart_sha256','audio_sha256','event_sha256'):
        assert not {r[k]for r in a if r[k]} & {r[k]for r in b if r[k]}, k
    return a,b
def parse(r):
    # Adapted from 24's allowlisted native mania parse: only exact named .osu bytes.
    base=(ROOT/'data-incoming').resolve();path=(base/r['pack']).resolve();member=r['member']
    assert path.is_relative_to(base) and path.suffix.lower()=='.osz' and member.lower().endswith('.osu')
    with zipfile.ZipFile(path) as z:
        info=z.getinfo(member);assert info.file_size<32*2**20
        raw=z.read(info)
    assert sha(raw)==r['chart_sha256']
    sect='';meta={};red=[];rows={}
    for line in raw.decode('utf-8-sig','replace').splitlines():
        line=line.strip()
        if not line or line.startswith('//'):continue
        if line.startswith('['):sect=line;continue
        if sect in ('[General]','[Difficulty]') and ':' in line:
            k,v=line.split(':',1);meta[k.strip()]=v.strip()
        elif sect=='[TimingPoints]':
            v=line.split(',');t,bl=float(v[0]),float(v[1])
            if math.isfinite(bl) and bl>0 and (len(v)<7 or v[6].strip()=='1'):
                assert math.isfinite(t);red.append((t,bl))
        elif sect=='[HitObjects]':
            v=line.split(',');x,t,typ=int(v[0]),int(v[2]),int(v[3]);c=min(3,x*4//512)
            assert 0<=x<=512 and (typ&129) in (1,128)
            h=int(v[5].split(':',1)[0])-t if typ&128 else 0
            assert not typ&128 or h>0
            d=rows.setdefault(t,{})
            assert c not in d
            d[c]=h
    assert int(meta.get('Mode','-1'))==3 and float(meta.get('CircleSize','-1'))==4 and int(meta.get('SpecialStyle','0'))==0
    assert rows and red
    # Red lines and LN masks: source is checked structurally, independent of interval size.
    red.sort();ptr=0;anchor,bl=red[0];until=[-10**12]*4;out=[]
    for t,rw in sorted(rows.items()):
        while ptr<len(red) and red[ptr][0]<=t:anchor,bl=red[ptr];ptr+=1
        assert all(until[c]<=t for c in rw)
        for c,n in rw.items():until[c]=t+n
        out.append((t,bl,((t-anchor)/bl)%1,tuple(sorted(rw.items()))))
    assert sum(len(x[3])for x in out)==int(r['heads']) and sum(n>0 for x in out for _,n in x[3])==int(r['ln_heads'])
    return out
def lg(g):return min(5.,math.log1p(max(0,g)/50))/5.
class State:
    def __init__(self):
        self.ends=[-10**12]*4;self.last=[None]*4
        self.hist=deque(maxlen=3);self.gaps=deque(maxlen=3)
        self.wins=[250,1000,4000];self.press=[[deque(),deque()]for _ in self.wins]
        self.previous=None
    def begin(self,t,bl,phase):
        delta=1000 if self.previous is None else t-self.previous
        self.curbusy=sum(1<<i for i,end in enumerate(self.ends)if end>t)
        base=[max(-4.,min(4.,math.log2(bl/500)))/4.,lg(delta),math.sin(phase*2*math.pi),math.cos(phase*2*math.pi)]+[(self.curbusy>>i)&1 for i in range(4)]
        lastmask=[]
        for i in range(3):
            z=self.hist[i][1] if i<len(self.hist) else 0
            lastmask.extend((z>>c)&1 for c in range(4))
        ages=[lg(t-a)if a is not None else 1. for a in self.last]
        load=[]
        for w,q,scale in zip(self.wins,self.press,(5.,20.,80.)):
            for h in range(2):
                while q[h] and q[h][0]<=t-w:q[h].popleft()
                load.append(len(q[h])/scale)
        prevgaps=[lg(self.gaps[i])if i<len(self.gaps)else 1. for i in range(3)]
        return base+lastmask+ages+load+prevgaps,self.curbusy
    def step(self,t,notes):
        mask=sum(1<<c for c,n in notes);assert mask and not mask&self.curbusy
        if self.previous is not None:self.gaps.appendleft(t-self.previous)
        self.previous=t;self.hist.appendleft((t,mask))
        for c,n in notes:
            self.last[c]=t;self.ends[c]=t+n
            for q in self.press:q[c//2].append(t)
    def flags(self,t):
        # Boolean events with history fixed, used for teacher expectation AND free rollout.
        # Magnitudes are descriptive bin thresholds, not sampler exclusions or difficulty labels.
        recentmask=sum(1<<c for c,a in enumerate(self.last) if a is not None and 50<=t-a<180)
        left=len(self.press[1][0]);right=len(self.press[1][1])
        h4=sum(len(q)for q in self.press[2])
        # One hand >=12 heads over trailing 1s, including current heads.
        high=(left+LEFT>=12)|(right+RIGHT>=12)
        partner=sum(1<<(c^1)for c in range(4)if self.curbusy&(1<<c))
        spread=np.zeros(15,bool);ladder=np.zeros(15,bool)
        if self.hist:
            prev,mask=self.hist[0]
            if mask.bit_count()==1 and 45<=t-prev<180:
                old=mask.bit_length()-1
                spread=(WIDTH==1)&((np.abs(np.arange(4)[None,:]-old)*BITS).max(1)>=2)
                if len(self.hist)>=3:
                    recent=list(self.hist)[:3]
                    valid=all(z.bit_count()==1 for a,z in recent)
                    valid=valid and all(45<=a-b<180 for (a,_),(b,_)in itertools.pairwise(recent))
                    if valid:
                        cs=[z.bit_length()-1 for a,z in reversed(recent)]
                        step=cs[1]-cs[0]
                        endpoint=cs[-1]+step
                        if abs(step)==1 and cs[2]-cs[1]==step and 0<=endpoint<4:ladder=OPTIONS==(1<<endpoint)
        return np.stack((WIDTH>=3,WIDTH==4,(OPTIONS&recentmask)!=0,RIGHT==0,LEFT==0,high,
                        h4+WIDTH>=64,spread,ladder,(OPTIONS&partner)!=0),axis=1).astype(np.uint8)
def prepare(specs,diag):
    X=[];Y=[];O=[];Gs=[];groups=Counter();by_chart=[];details=[]
    for ix,r in enumerate(specs):
        rr=parse(r);s=State();xx=[];yy=[];oo=[];ff=[];segments=[];run=[]
        def close():
            if len(run)>=32 and run[-1][0]-run[0][0]>=1500:segments.append(tuple(run))
            run.clear()
        for t,bl,phase,notes in rr:
            v,b=s.begin(t,bl,phase);assert len(v)==DIM
            mask=sum(1<<c for c,n in notes)
            xx.append(v);yy.append(mask-1);oo.append(b)
            if diag:
                ff.append(s.flags(t))
                if b==0 and not any(n for c,n in notes):run.append((t,bl,phase,notes))
                else:close()
            s.step(t,notes)
        if diag:
            close()
            # longest LN-free run per diagnostic chart, first <=256 rows.
            segment=max(segments,key=len,default=())[:256]
            # If cap at 256 truncates the selected run too early, still only evaluate cap; no target-informed selection.
        xa=np.asarray(xx,dtype=np.float32);ya=np.asarray(yy,np.int64);oa=np.asarray(oo,np.uint8)
        if diag:by_chart.append((r['song_group'],r['folder'],xa,ya,oa,np.asarray(ff,np.uint8),segment))
        else:
            X.append(xa);Y.append(ya);O.append(oa);groups[r['song_group']]+=len(rr);Gs.append(r['song_group'])
        details.append(dict(group=r['song_group'],folder=r['folder'],rows=len(rr),heads=int(r['heads']),LN=int(r['ln_heads'])))
        if ix%40==39:log('prepare',split='internal_diagnostic' if diag else 'fit',charts=ix+1,total=len(specs));guard('prepare-d' if diag else 'prepare-f')
    if diag:return by_chart,details
    weights=np.concatenate([np.full(len(x),1/groups[g],dtype=np.float32)for g,x in zip(Gs,X)])
    weights*=len(weights)/weights.sum()
    return (np.concatenate(X),np.concatenate(Y),np.concatenate(O),weights),details
class Net(nn.Module):
    def __init__(self):
        super().__init__();self.m=nn.Sequential(nn.Linear(DIM,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,15))
    def forward(self,x):return self.m(x)
def masked(m,b):
    return m.masked_fill(torch.bitwise_and(b.long().unsqueeze(-1),torch.arange(1,16,device=m.device))!=0,-1e9)
def features(x,wide):
    if wide:return x
    x=x.clone();x[:,BASE:]=0.;return x
def fit(X,y,o,w,wide,label):
    torch.manual_seed(SEED);rng=np.random.default_rng(SEED)
    model=Net().to(DEV);opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.0003)
    params=sum(p.numel()for p in model.parameters())
    N=len(X);history=[];t0=time.perf_counter()
    for epoch in range(EPOCHS):
        guard(label+'-epoch-'+str(epoch+1))
        order=rng.permutation(N);tot=0.
        model.train()
        for i in range(0,N,BS):
            z=order[i:i+BS]
            x=features(torch.as_tensor(X[z],device=DEV),wide)
            Y=torch.as_tensor(y[z],device=DEV);b=torch.as_tensor(o[z],device=DEV);W=torch.as_tensor(w[z],device=DEV)
            opt.zero_grad(set_to_none=True)
            loss=(F.cross_entropy(masked(model(x),b),Y,reduction='none')*W).mean()
            assert torch.isfinite(loss)
            loss.backward();opt.step();tot+=float(loss.detach())*len(z)
        history.append(tot/N/math.log(2));log('epoch',variant=label,n=epoch+1,loss_bits=history[-1])
    state={k:v.detach().cpu() for k,v in model.state_dict().items()}
    f=D/(label+'.pt')
    if f.exists():raise RuntimeError('weights already exist')
    torch.save(dict(state_dict=state,features=DIM,context=wide,feature_base=BASE,training_seed=SEED,source=SHA),f)
    result=dict(history_bits=history,steps_per_epoch=math.ceil(N/BS),params=params,seconds=round(time.perf_counter()-t0,2))
    return model,result
def teacher(model,d,wide):
    by=defaultdict(lambda:dict(n=0,nll=0.,top1=0,true=np.zeros(len(FLAG_NAMES)),pred=np.zeros(len(FLAG_NAMES))))
    folders=defaultdict(lambda:defaultdict(lambda:dict(n=0,nll=0.,top1=0,true=np.zeros(len(FLAG_NAMES)),pred=np.zeros(len(FLAG_NAMES)))))
    model.eval()
    with torch.no_grad():
        for g,folder,X,y,o,flags,seg in d:
            q=by[g];fq=folders[folder][g];q['n']+=len(y);fq['n']+=len(y)
            for start in range(0,len(y),BS):
                s=slice(start,start+BS)
                logits=masked(model(features(torch.as_tensor(X[s],device=DEV),wide)),torch.as_tensor(o[s],device=DEV))
                p=logits.softmax(1).cpu().numpy();yy=y[s];ii=np.arange(len(yy));f=flags[s]
                loss=float((-np.log2(np.maximum(p[ii,yy],1e-30))).sum());top=int((p.argmax(1)==yy).sum());truth=f[ii,yy].sum(0);expected=np.einsum('nm,nmf->f',p,f)
                for r in (q,fq):r['nll']+=loss;r['top1']+=top;r['true']+=truth;r['pred']+=expected
    return by,folders
def summarize(by):
    n=sum(q['n']for q in by.values());ks=list(by)
    ret=dict(groups=len(ks),rows=n,macro_NLL_bits=float(np.mean([v['nll']/v['n'] for v in by.values()])),
             macro_top1=float(np.mean([v['top1']/v['n'] for v in by.values()])))
    ret['patterns']={name:dict(actual=float(np.mean([v['true'][i]/v['n']for v in by.values()])),
        predicted=float(np.mean([v['pred'][i]/v['n']for v in by.values()])),
        group_MAE=float(np.mean([abs(v['pred'][i]-v['true'][i])/v['n']for v in by.values()]))) for i,name in enumerate(FLAG_NAMES)}
    return ret
def rollout(m,d,wide,seed):
    # Selected complete LN-free runs only: supplied row times/tempo, never future lanes. Cold start.
    segs=[(g,seg)for g,f,X,y,o,flags,seg in d if seg]
    rng=np.random.default_rng(seed);states=[State()for g,s in segs];truth=[State()for g,s in segs]
    chosen=defaultdict(lambda:dict(n=0,actual=np.zeros(len(FLAG_NAMES)),pred=np.zeros(len(FLAG_NAMES))))
    model=m.cpu().eval()
    with torch.no_grad():
        for i in range(max((len(s)for g,s in segs),default=0)):
            ids=[j for j,(g,s)in enumerate(segs)if i<len(s)];v=[];flags=[]
            for j in ids:
                g,s=segs[j];t,bl,ph,notes=s[i];st=states[j];real=truth[j]
                x,b=st.begin(t,bl,ph);assert b==0;v.append(x);flags.append(st.flags(t))
                _,b2=real.begin(t,bl,ph);assert b2==0
                actual=sum(1<<c for c,n in notes)-1
                chosen[g]['actual']+=real.flags(t)[actual];real.step(t,notes)
            p=model(features(torch.tensor(np.asarray(v),dtype=torch.float32),wide)).softmax(1).numpy()
            z=np.minimum(14,(p.cumsum(1)<rng.random((len(ids),1))).sum(1))
            for j,k,mk in zip(ids,range(len(ids)),z):
                g,s=segs[j];t,bl,ph,_=s[i]
                chosen[g]['pred']+=flags[k][mk];chosen[g]['n']+=1
                states[j].step(t,[(c,0)for c in range(4)if (int(mk)+1)&(1<<c)])
    return dict(groups=len(chosen),charts=len(segs),rows=sum(v['n']for v in chosen.values()),
                patterns={name:dict(actual=float(np.mean([v['actual'][i]/v['n']for v in chosen.values()])),
                sampled=float(np.mean([v['pred'][i]/v['n']for v in chosen.values()])),
                group_MAE=float(np.mean([abs(v['actual'][i]-v['pred'][i])/v['n']for v in chosen.values()]))) for i,name in enumerate(FLAG_NAMES)})
def selftest():
    s=State();v,b=s.begin(0,500,0.);assert len(v)==DIM and b==0
    s.step(0,[(0,300)]);v,b=s.begin(80,500,0.);assert b==1 and s.flags(80)[1,9] # mate1 alone with lane0 held
    s.step(80,[(1,0)]);v,b=s.begin(150,500,0.);assert b==1 and s.flags(150)[1,2]
    q=State()
    for i in range(3):q.begin(90*i,500,0.);q.step(90*i,[(i,0)])
    q.begin(270,500,0.);assert q.flags(270)[7,8] and not q.flags(270)[3,8]
    q.begin(270,500,0.);assert np.isfinite(q.flags(270)).all()
    logits=masked(torch.zeros(1,15),torch.tensor([3]));assert all(logits[0,i]<-1e8 for i in range(15)if (i+1)&3)
    log('selftest_pass')
def main():
    if os.name=='nt':
        k=ctypes.WinDLL('kernel32',use_last_error=True)
        k.GetCurrentProcess.restype=ctypes.c_void_p
        k.SetPriorityClass.argtypes=(ctypes.c_void_p,ctypes.c_uint)
        k.GetPriorityClass.argtypes=(ctypes.c_void_p,)
        h=k.GetCurrentProcess()
        ok=k.SetPriorityClass(h,0x4000);p=k.GetPriorityClass(h)
        if p!=0x4000:raise RuntimeError('below-normal priority not set; err '+str(ctypes.get_last_error()))
        log('priority',priority_class=p)
    torch.set_num_threads(2);torch.set_num_interop_threads(1);selftest()
    guard('before_cuda');assert torch.cuda.is_available()
    torch.cuda.set_per_process_memory_fraction(LIMIT,0)
    log('cuda',name=torch.cuda.get_device_name(0),torch=torch.__version__,cuda=torch.version.cuda,limit=LIMIT)
    a,b=partition()
    write('partition.json',dict(train_manifest_sha=SHA,fit_charts=len(a),diagnostic_charts=len(b),
        fit_groups=sorted({r['song_group']for r in a}),diagnostic_groups=sorted({r['song_group']for r in b}),
        fit_folders=dict(Counter(r['folder']for r in a)),diagnostic_folders=dict(Counter(r['folder']for r in b)),
        identity_overlap={k:0 for k in ('song_group','pack_sha256','chart_sha256','audio_sha256','event_sha256')}))
    P,det=prepare(a,False);d,d_det=prepare(b,True)
    log('prepared',fit_rows=len(P[0]),diagnostic_rows=sum(len(x[3])for x in d))
    train_data={}
    for wide,label in ((False,'baseline'),(True,'context')):
        m,train=fit(*P,wide,label)
        diag,folders=teacher(m,d,wide);summary=summarize(diag)
        roll=rollout(m,d,wide,SEED+15)
        train_data[label]=dict(training=train,diagnostic=summary,diagnostic_by_weak_folder={f:summarize(v)for f,v in folders.items()},rollout_tap_only=roll,
            per_group_NLL={g:q['nll']/q['n']for g,q in diag.items()})
        guard(label+'-done')
        log('result',variant=label,macro_bits=summary['macro_NLL_bits'])
        del m
    res=dict(scope='within frozen TRAIN only; weak source labels; no V3 raw, no external validation/holdout/audio',
       group_split='fixed 25 SHA-ranked song groups internal diagnostic; no model selection/threshold tuning',
       fit_totals={k:sum(x[k]for x in det)for k in ('rows','heads','LN')},diagnostic_totals={k:sum(x[k]for x in d_det)for k in ('rows','heads','LN')},
       data=train_data,context_groups_better_NLL=sum(train_data['context']['per_group_NLL'][g]<v for g,v in train_data['baseline']['per_group_NLL'].items()),
       resource=dict(watch=WATCH,peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,total_s=round(time.perf_counter()-T0,2)),
       promotion=False)
    write('result.json',res);log('complete',macro_bits=[train_data[k]['diagnostic']['macro_NLL_bits']for k in train_data],deploy=False)
if __name__=='__main__':main()
