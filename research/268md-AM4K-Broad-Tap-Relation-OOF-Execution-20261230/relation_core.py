"""Pure legal-geometry relation extraction and mother-balanced fixed segment prior.
No data I/O, model fitting, raw files, audio access, or default changes.
"""
from fractions import Fraction as Q
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product
from math import log
FAMILIES=('broad_tap','multi_anchor','stair','alternate')
TOKENS=FAMILIES+('NONE',)
LENGTHS=('1','2','3+')
FLOOR=1e-3
def need(ok,msg):
    if not ok:raise ValueError(msg)
def pressure_band(rate):
    need(rate>=0,'nonnegative pressure')
    return 'low' if rate<10.5 else 'mid' if rate<14.5 else 'high' if rate<18 else 'very_high'
def run_band(n):
    need(n>=3,'fast run length')
    return '3' if n==3 else '4-7' if n<=7 else '8+'
def length_band(n):
    need(n>=1,'segment length')
    return str(n) if n<3 else '3+'
def layer(pressure,n):
    p=pressure if isinstance(pressure,str) else pressure_band(pressure)
    need(p in ('low','mid','high','very_high'),'known pressure')
    return p+'|'+run_band(n)
def anchored(a,b):
    return a!=b and bool(a&b) and max(a.bit_count(),b.bit_count())>=2
def cadence(a,b,da,db):
    return 25<=min(a,b) and max(a,b)<=200 and (Q(max(a,b),min(a,b))<=Q(5,4) or max(da,db)<=Q(5,4)*min(da,db))
def lohi(opts,fixed):
    taps=[tuple(sorted({z&~f for z in o})) for o,f in zip(opts,fixed)]
    vals=[(a&b&c).bit_count() for a,b,c in product(*taps)]
    return min(vals),max(vals)
def strict(a,b,c):
    if not all(z.bit_count()==1 for z in (a,b,c)):return False,False
    x,y,z=(v.bit_length()-1 for v in (a,b,c));u=y-x;v=z-y
    return (abs(u)==1 and u==v, x//2==z//2!=y//2)
@lru_cache(maxsize=65536)
def row_table(ops,fixed,width,reg,strict_ok):
    """Pure window: len2 at the first pair; len3 for subsequent rows.
    Effective per-family geometric opportunities reflect exclusive broad precedence.
    Known unavoidable or impossible motifs get no token and no reward.
    """
    n=len(ops);need(n in (2,3),'window size')
    tuples=tuple(product(*ops))
    bmin,bmax=lohi(ops,fixed) if n==3 and reg and max(width)>1 else (0,0)
    broad_possible=bmax>bmin
    # Original anchor uses full masks, INCLUDING fixed LN heads, and exact old variable condition.
    anchor_vals={anchored(p[-2],p[-1]) for p in tuples} if max(width[-2:])>=2 else {False}
    anchor_possible=len(anchor_vals)>1
    strict_vals=[strict(*p) for p in tuples] if n==3 and strict_ok else [(False,False)]*len(tuples)
    stair_possible=len({v[0]for v in strict_vals})>1
    alt_possible=len({v[1]for v in strict_vals})>1
    raw={}
    for p,(st,alt) in zip(tuples,strict_vals):
        # Only this broad-tap repeat removes fixed LN heads independently each row.
        broad=False
        if broad_possible:
            a,b,c=(z&~f for z,f in zip(p,fixed));nrep=(a&b&c).bit_count()
            need(bmin<=nrep<=bmax,'ordinary tap intersection inside geometry range')
            broad=nrep>bmin
        raw[p]='broad_tap' if broad else 'multi_anchor' if anchor_possible and anchored(p[-2],p[-1]) else 'stair' if stair_possible and st else 'alternate' if alt_possible and alt else 'NONE'
    found=set(raw.values())
    # A token must be switchable after precedence, not just possible in a forced full-window.
    eff=tuple(k for k in FAMILIES if k in found and len(found)>1)
    if not eff:return dict(table={p:'UNKNOWN'for p in tuples},opportunities=(),broad_min=bmin,broad_max=bmax)
    return dict(table=raw,opportunities=eff,broad_min=bmin,broad_max=bmax)
def precompute(g,opts,beats,runs):
    """All indices global to g. Candidate options are provided legal masks only.
    Return per-global-row geometry token tables and independent runs.
    """
    N=len(g);need(len(opts)==len(beats)==N and all(g[i][0]<g[i+1][0] and beats[i]<beats[i+1] for i in range(N-1)),'geometry clocks')
    legal=[]
    for (t,w,hold,busy,fixed),op in zip(g,opts):
        v=tuple(sorted(set(map(int,op))))
        need(v and all(1<=x<=15 and x.bit_count()==w and not x&busy and x&fixed==fixed for x in v),'legal geometry options')
        need(set(v)=={x for x in range(1,16)if x.bit_count()==w and not x&busy and x&fixed==fixed},'complete options, no pruning before min')
        legal.append(v)
    tables={};rr=[];seen=set()
    for a,b in runs:
        a,b=int(a),int(b);need(0<=a<b<=N and b-a>=3 and not seen.intersection(range(a,b)),'disjoint fast runs')
        seen.update(range(a,b));rr.append((a,b))
        for j in range(a+1,b):
            a0=max(a,j-2);idx=range(a0,j+1)
            op=tuple(legal[k]for k in idx);fix=tuple(g[k][4]for k in idx);wid=tuple(g[k][1]for k in idx)
            reg=False;sk=False
            if len(op)==3:
                reg=cadence(g[j-1][0]-g[j-2][0],g[j][0]-g[j-1][0],beats[j-1]-beats[j-2],beats[j]-beats[j-1])
                sk=all(w==1 for w in wid) and all(not g[k][2] for k in idx)
            tables[j]=row_table(op,fix,wid,reg,sk)
    return dict(rows=N,runs=tuple(rr),tables=tables,legal=tuple(legal))
def token_at(plan,row,prev2,prev1,current):
    """Caller may pass prev2=None on first edge. Global row index."""
    need(current in plan['legal'][row],'current legal')
    tb=plan['tables'].get(row)
    if tb is None:return 'UNKNOWN'
    key=(prev1,current) if prev2 is None else (prev2,prev1,current)
    # Caller can use absolute prev2 even on first pair: ignore it if table expects a pair.
    if key not in tb['table'] and (prev1,current) in tb['table']:key=(prev1,current)
    need(key in tb['table'],'exact legal previous options')
    return tb['table'][key]
def tokens(plan,masks,run_index=None,local=False):
    """Full masks, or one run's local sequence with run_index and local=True."""
    rr=plan['runs'] if run_index is None else (plan['runs'][run_index],)
    need(not local or run_index is not None,'local needs a run')
    if local:need(len(masks)==rr[0][1]-rr[0][0],'local mask count')
    else:need(len(masks)==plan['rows'],'global mask count')
    out=[]
    for a,b in rr:
        seq=masks if local else masks[a:b]
        need(all(int(z) in plan['legal'][a+k] for k,z in enumerate(seq)),'run masks legal')
        v=[]
        for k,z in enumerate(seq):
            v.append(token_at(plan,a+k,seq[k-2] if k>=2 else None,seq[k-1]if k else None,z))
        out.append(tuple(v))
    return out[0]if run_index is not None else tuple(out)
def segments(seq):
    """Maximal continuous equal tokens. UNKNOWN breaks a segment, never counted."""
    out=[];k=0
    while k<len(seq):
        a=k;f=seq[k];k+=1
        while k<len(seq) and seq[k]==f:k+=1
        need(f in TOKENS or f=='UNKNOWN','known token')
        if f!='UNKNOWN':out.append((f,k-a,a,k))
    return tuple(out)
def segment_key(f,n):
    return f+'|'+length_band(n)
def census(plan,masks,pressure):
    """JSON-ready segment counts by fixed pressure/run length layer, plus support."""
    seqs=tokens(plan,masks);counts=defaultdict(Counter);opp=Counter();runs=0;num=0
    for (a,b),seq in zip(plan['runs'],seqs):
        lay=layer(pressure,b-a);runs+=1
        for j in range(a+1,b):opp.update(plan['tables'][j]['opportunities'])
        for f,n,_,_ in segments(seq):
            counts[lay][segment_key(f,n)]+=1;num+=1
    return dict(counts={k:dict(v)for k,v in counts.items()},opportunities=dict(opp),segments=num,runs=runs)
def segment_weight(prior,f,n,lay):
    if f=='UNKNOWN':return 0.
    if f!='NONE' and not prior['family_support'][f]['supported']:return 0.
    key=segment_key(f,n);p=prior['layers'].get(lay,prior['global'])
    return float(p['log_ratio'][key])
def score_run(prior,plan,run_index,masks,pressure,local=False):
    a,b=plan['runs'][run_index];lay=layer(pressure,b-a)
    ss=segments(tokens(plan,masks,run_index,local))
    vals=[segment_weight(prior,f,n,lay)for f,n,_,_ in ss]
    return sum(vals)/len(vals) if vals else 0.
def score_prior(prior,plan,masks,pressure):
    """Each run segment receives exactly one weight; per-chart segment average."""
    vals=[]
    for k,seq in enumerate(tokens(plan,masks)):
        a,b=plan['runs'][k];lay=layer(pressure,b-a)
        vals.extend(segment_weight(prior,f,n,lay) for f,n,_,_ in segments(seq))
    return sum(vals)/len(vals) if vals else 0.
def support_only(records):
    """Same actual common-mother compressed support, WITHOUT fitting any log ratios."""
    by=defaultdict(lambda:{'author':Counter(),'a0':Counter()})
    allkey=[segment_key(f,int(n)if n!='3+' else 3)for f in TOKENS for n in LENGTHS]
    for r in records:
        m=r['mother'];need(bool(m),'mother group')
        for arm in ('author','a0'):
            for lay,x in r[arm]['counts'].items():
                for k,v in x.items():need(k in allkey and int(v)==v and v>=0,'segment count')
                by[m][arm].update(x)
    common=[z for z in by.values()if all(sum(z[arm].values())>0 for arm in ('author','a0'))]
    fam={}
    for f in FAMILIES:
        v=[sum(n for k,n in z['author'].items()if k.startswith(f+'|'))for z in common]
        total=sum(v);top=max(v)/total if total else None
        fam[f]=dict(mothers=sum(n>0 for n in v),segments=total,common_author_a0_mothers=len(common),top_mother_fraction=top,supported=sum(n>0 for n in v)>=5 and total>=40 and top is not None and top<=.45)
    return dict(family_support=fam,all_families_supported=all(x['supported']for x in fam.values()),common_global_mothers=len(common))
def fit_prior(records):
    """Each record: {'mother':id,'author':census_result,'a0':census_result}.
    Within mother/layer sum all frozen-chart segment counts; normalize per arm, then
    equal weight for common supported mothers. Global fallback; fixed floor, clamp.
    """
    by=defaultdict(lambda:defaultdict(lambda:{'author':Counter(),'a0':Counter()}))
    allkey=[segment_key(f,int(n)if n!='3+' else 3)for f in TOKENS for n in LENGTHS]
    for r in records:
        m=r['mother'];need(bool(m),'mother group')
        for arm in ('author','a0'):
            counts=r[arm]['counts']
            for lay,x in counts.items():
                for k,v in x.items():need(k in allkey and int(v)==v and v>=0,'segment count')
                by[m][lay][arm].update(x);by[m]['global'][arm].update(x)
    def aggregate(lay):
        groups=[z[lay] for z in by.values() if lay in z and all(sum(z[lay][arm].values())>0 for arm in ('author','a0'))]
        if not groups:return dict(mothers=0,author={},a0={},log_ratio={k:0. for k in allkey})
        freq={}
        for arm in ('author','a0'):
            freq[arm]={k:sum(x[arm][k]/sum(x[arm].values())for x in groups)/len(groups) for k in allkey}
        lr={k:max(-1.5,min(1.5,log(max(FLOOR,freq['author'][k])/max(FLOOR,freq['a0'][k])))) for k in allkey}
        return dict(mothers=len(groups),author=freq['author'],a0=freq['a0'],log_ratio=lr)
    fam={}
    common=[z['global']for z in by.values()if all(sum(z['global'][arm].values())>0 for arm in ('author','a0'))]
    for f in FAMILIES:
        v=[sum(n for k,n in z['author'].items()if k.startswith(f+'|'))for z in common]
        total=sum(v);top=max(v)/total if total else None
        fam[f]=dict(mothers=sum(n>0 for n in v),segments=total,common_author_a0_mothers=len(common),top_mother_fraction=top,supported=sum(n>0 for n in v)>=5 and total>=40 and top is not None and top<=.45)
    gl=aggregate('global')
    # Whole-fold support insufficient => no scoring, caller records stopped/UNKNOWN.
    if gl['mothers']<5:gl['log_ratio']={k:0. for k in allkey}
    layers={}
    for lay in sorted({k for x in by.values()for k in x if k!='global'}):
        a=aggregate(lay)
        if a['mothers']>=5:layers[lay]=a
    return dict(global_=gl, **{'global':gl}, layers=layers,family_support=fam,all_families_supported=all(x['supported']for x in fam.values()),minimum_layer_mothers=5,frequency_floor=FLOOR,log_ratio_clip=1.5)
