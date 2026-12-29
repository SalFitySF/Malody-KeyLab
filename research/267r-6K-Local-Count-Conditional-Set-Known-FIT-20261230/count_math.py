import numpy as np
from fractions import Fraction
from bisect import bisect_right
import math
MAX_N=512
MAX_WINDOWS=10000
EPS=1e-6
TOLS=(20,30)
D_COUNT=40
D_RANK=36
EPOCHS=6
SEED=267701
LR=.02
L2=.0002
CLIP_GRAD=5.
SHUFFLE_SEEDS=(267801,267802,267803)
CONTEXT=np.arange(18,30)
def need(x,s):
    if not x:raise ValueError(s)
def lse(v):
    m=np.max(v);return float(m+np.log(np.exp(v-m).sum()))
def softmax_log(v):
    v=np.asarray(v,np.float64);return v-lse(v)
def logit(p):
    p=np.clip(np.asarray(p,np.float64),EPS,1-EPS)
    return np.log(p)-np.log1p(-p)
def log_dp(s,k=None):
    s=np.asarray(s,np.float64);n=len(s);k=n if k is None else int(k)
    need(s.ndim==1 and np.isfinite(s).all() and 0<=k<=n<=MAX_N,'exact set size resource and finite logits')
    F=np.full((n+1,k+1),-np.inf,np.float64);F[:,0]=0
    for i in range(1,n+1):
        j=min(i,k);F[i,1:j+1]=np.logaddexp(F[i-1,1:j+1],s[i-1]+F[i-1,:j])
    return F
def mixture_marginals(s,pk):
    n=len(s);pk=np.asarray(pk,np.float64);k=len(pk)-1
    need(0<=k<=n and np.all(pk>=0) and np.isfinite(pk).all() and abs(pk.sum()-1)<1e-9,'exact K probability')
    F=log_dp(s,k);adj=pk.copy();out=np.zeros(n,np.float64)
    for i in range(n,0,-1):
        j=min(i,k);prev=np.zeros(k+1,np.float64)
        take=np.exp(s[i-1]+F[i-1,:j]-F[i,1:j+1]);skip=np.exp(F[i-1,:j+1]-F[i,:j+1])
        # reverse-mode over all supported cardinalities simultaneously
        choose=adj[1:j+1]*take;prev[:j]+=choose;prev[:j+1]+=adj[:j+1]*skip;out[i-1]=choose.sum();adj=prev
    need(np.all(out>=-1e-11)and np.all(out<=1+1e-11) and abs(out.sum()-np.dot(np.arange(k+1),pk))<1e-7,'marginal cardinality conservation')
    return np.clip(out,0,1)
def baseline(p):
    p=np.clip(np.asarray(p,np.float64),EPS,1-EPS);s=logit(p);F=log_dp(s);return s,softmax_log(F[-1]+np.log1p(-p).sum())
def count_basis(n):
    if n==0:return np.zeros((1,3),np.float64)
    k=np.arange(n+1,dtype=np.float64);root=np.sqrt(n)
    return np.stack((k/root,4*k*(n-k)/(n*root),k==0),axis=1)
def count_logp(base,x,W):
    b=count_basis(len(base)-1);return softmax_log(base+b@(x@W))
def count_loss_grad(base,x,W,k):
    n=len(base)-1;need(0<=k<=n,'known cardinality target exact')
    b=count_basis(n);lp=count_logp(base,x,W);p=np.exp(lp);g=p@b-b[k]
    return float(-lp[k]),np.outer(x,g)
def rank_loss(s,y,k):
    # Unknown(-1) is integrated over all compatible completions, not labeled negative.
    s=np.asarray(s,np.float64);y=np.asarray(y,np.int8);n=len(s);P=y==1;U=y<0;target=int(k)-int(P.sum())
    need(y.shape==s.shape and np.all(np.isin(y,[-1,0,1])) and 0<=target<=int(U.sum())and 0<=k<=n,'consistent partially observed fixed-cardinality subset')
    if k==0 or k==n or np.all(U):return 0.,np.zeros(n,np.float64)
    F=log_dp(s,k);G=log_dp(s[U],target);loss=F[-1,k]-s[P].sum()-G[-1,target]
    q=np.zeros(k+1);q[-1]=1;gu=np.zeros(target+1);gu[-1]=1
    g=mixture_marginals(s,q)-P.astype(float);g[U]-=mixture_marginals(s[U],gu)
    need(loss>=-1e-8 and np.isfinite(g).all() and abs(g.sum())<1e-7,'conditional loss/gradient exact')
    return float(max(0,loss)),g
def exact_max_and_mandatory(c,r,tol):
    n=len(c);m=len(r)
    if not n or not m:return 0,np.zeros(n,bool)
    need(n*m<=5_000_000,'local reference component resource guard')
    d=np.abs(c[:,None]-r[None,:]);edge=d<=tol;mag=min(n,m)*tol+1
    F=np.zeros((n+1,m+1),np.int64);B=np.zeros_like(F)
    for i in range(n):F[i+1,1:]=np.maximum.accumulate(np.maximum(F[i,1:],np.where(edge[i],F[i,:-1]+mag-d[i],-1)))
    for i in range(n-1,-1,-1):B[i,:-1]=np.maximum.accumulate(np.maximum(B[i+1,:-1],np.where(edge[i],B[i+1,1:]+mag-d[i],-1))[::-1])[::-1]
    v=int(F[-1,-1]);need(v==int(B[0,0]),'exact cardinality/min-distance optimal DP')
    card=(v+mag-1)//mag
    return card,np.max(F[:-1]+B[1:],axis=1)<v
def global_mandatory(t,r,tol):
    t=np.asarray(t,np.int64);r=np.asarray(r,np.int64);need(np.all(np.diff(t)>0)and np.all(np.diff(r)>0),'exact sorted clocks')
    if len(r)==0:return np.zeros(len(t),np.int8)
    ri=np.searchsorted(r,t);dist=np.minimum(np.abs(t-r[np.clip(ri,0,len(r)-1)]),np.abs(t-r[np.clip(ri-1,0,len(r)-1)]))
    y=np.where(dist>70,0,-1).astype(np.int8);lo=np.searchsorted(r,t-tol,'left');hi=np.searchsorted(r,t+tol,'right');ci=np.flatnonzero(lo<hi);pos=0
    while pos<len(ci):
        st=pos;left=int(lo[ci[pos]]);right=int(hi[ci[pos]]);pos+=1
        while pos<len(ci) and lo[ci[pos]]<right:
            right=max(right,int(hi[ci[pos]]));pos+=1
        ii=ci[st:pos];_,must=exact_max_and_mandatory(t[ii],r[left:right],tol);y[ii[must]]=1
    return y
def max_count(t,r,tol):
    # Greedy reaches maximal interval-matching cardinality; exact test vs ordered DP.
    i=j=n=0
    while i<len(t)and j<len(r):
        if t[i]<r[j]-tol:i+=1
        elif r[j]<t[i]-tol:j+=1
        else:n+=1;i+=1;j+=1
    return n
class Clock:
    def __init__(self,red):
        z={}
        for t,p in red:
            t,p=Fraction(str(t)),Fraction(str(p));need(p>0 and (t not in z or z[t]==p),'native redline')
            z[t]=p
        need(z,'explicit native clock')
        self.ms=sorted(z);self.p=[z[t]for t in self.ms];self.b=[Fraction(0)]
        for i in range(1,len(z)):
            v=self.b[-1]+(self.ms[i]-self.ms[i-1])/self.p[i-1]
            need(v>self.b[-1]and v.numerator.bit_length()<=4096 and v.denominator.bit_length()<=4096,'finite exact rational red clock')
            self.b.append(v)
    def ti(self,t):return max(0,bisect_right(self.ms,Fraction(t))-1)
    def bi(self,b):return max(0,bisect_right(self.b,Fraction(b))-1)
    def beat(self,t):
        t=Fraction(t);i=self.ti(t);return self.b[i]+(t-self.ms[i])/self.p[i]
    def time(self,b):
        b=Fraction(b);i=self.bi(b);return self.ms[i]+(b-self.b[i])*self.p[i]
    def bpm(self,t):return Fraction(60000)/self.p[self.ti(t)]
    def window(self,t):return math.floor(self.beat(t)/2)
    def bounds(self,w):return self.time(2*w),self.time(2*w+2)
def window_grid(red,samples,t):
    d=Fraction(int(samples),24);c=Clock(red);left=c.window(0);right=math.ceil(c.beat(d)/2)-1
    need(left<=right and right-left+1<=MAX_WINDOWS,'full physical window resource')
    w=np.arange(left,right+1,dtype=np.int64);b=[c.bounds(int(k))for k in w]
    need(all(a<v for a,v in b)and all(b[k][1]==b[k+1][0]for k in range(len(b)-1)),'exact contiguous half-open native windows')
    ids=np.asarray([c.window(int(x))-left for x in t],np.int32);need(np.all((ids>=0)&(ids<len(w))) and np.all(np.diff(ids)>=0),'every fixed candidate in native half-open window')
    n=np.bincount(ids,minlength=len(w));need(np.max(n,initial=0)<=MAX_N,'no candidate truncation; window size guard')
    off=np.r_[0,np.cumsum(n)].astype(np.int64)
    return c,d,w,b,ids,off
def rapid_rows(r):
    v=np.zeros(len(r),bool);g=np.diff(r);good=(g>=30)&(g<=120);a=0
    while a<len(good):
        if not good[a]:a+=1;continue
        b=a+1
        while b<len(good)and good[b]:b+=1
        if b-a>=2:v[a:b+1]=True
        a=b
    return v
def targets(a,refs,clock,duration,tol):
    t=a['t'];r=np.asarray(refs,np.int64);need(np.all(np.diff(r)>0)and len(r)>0 and r[0]>=0 and r[-1]<duration,'exact authorized native rows')
    w=a['w'];nw=len(w);off=a['off'];ri=np.asarray([clock.window(int(x))-int(w[0])for x in r],np.int32);need(np.all((ri>=0)&(ri<nw)),'reference half-open roles')
    ci=a['cid'];counts=np.bincount(ri,minlength=nw);roff=np.r_[0,np.cumsum(counts)]
    y=global_mandatory(t,r,tol);cross=np.zeros(nw,bool)
    lo=np.searchsorted(r,t-tol,'left');hi=np.searchsorted(r,t+tol,'right')
    for j in np.flatnonzero(lo<hi):
        z=ri[lo[j]:hi[j]];qq=z[z!=ci[j]]
        if len(qq):cross[ci[j]]=True;cross[qq]=True
    cap=np.zeros(nw,bool);inform=np.zeros(nw,bool);valid=np.zeros(nw,bool);rr=rapid_rows(r)
    refweak=a['frame_energy'][np.clip((r+5)//10,0,len(a['frame_energy'])-1)]<=a['weak_energy_floor']
    fastwin=np.zeros(nw,bool);weakwin=np.zeros(nw,bool)
    for k in range(nw):
        i,j=off[k:k+2];m,n=roff[k:k+2];ktrue=int(counts[k])
        cap[k]=max_count(t[i:j],r[m:n],tol)<ktrue;valid[k]=not(cross[k]or cap[k])
        if valid[k]:
            z=y[i:j];need((z==1).sum()<=ktrue<=(z!=0).sum() and ktrue<=j-i,'complete target feasible with partial knowledge')
            inform[k]=0<ktrue<j-i and np.any(z>=0)
        fastwin[k]=np.any(rr[m:n]);weakwin[k]=np.any(refweak[m:n])
    # Candidate-level rapid proxy only among reliable author-selected, near a native rapid phrase row.
    rrrows=r[rr];fastcandidate=np.zeros(len(t),bool)
    if len(rrrows):
        ii=np.searchsorted(rrrows,t);dist=np.minimum(np.abs(t-rrrows[np.clip(ii,0,len(rrrows)-1)]),np.abs(t-rrrows[np.clip(ii-1,0,len(rrrows)-1)]));fastcandidate=(y==1)&(dist<=tol)
    return dict(y=y,count=counts.astype(np.int32),valid=valid,cross=cross,cap=cap,inform=inform,fastwin=fastwin,weakwin=weakwin,restwin=counts==0,highwin=counts>=6,fastcandidate=fastcandidate,weakcandidate=(y==1)&a['weak_candidate'],tail_candidate=(y==0)&(t>r[-1]+500))
