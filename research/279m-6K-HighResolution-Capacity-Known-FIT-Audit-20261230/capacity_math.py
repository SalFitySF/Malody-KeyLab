"""Numerical capacity audit. Integer sample clocks (24k); no music or labels here."""
import numpy as np

def need(ok, reason):
    if not bool(ok): raise ValueError(reason)

def clock(a):
    a=np.asarray(a)
    need(a.ndim==1 and a.dtype==np.int64 and np.all(a>=0) and np.all(np.diff(a)>0),'ordered unique integer sample centers')
    return a

def matched(c,r,tol,reverse=False):
    c,r=clock(c),clock(r);need(type(tol)==int and tol>=0,'integer tolerance')
    out=np.zeros(len(r),bool)
    # Earliest-first and latest-first both attain maximum cardinality on ordered interval graph.
    if reverse:
        i,j=len(c)-1,len(r)-1
        while i>=0 and j>=0:
            diff=int(c[i])-int(r[j])
            if diff>tol:i-=1
            elif diff< -tol:j-=1
            else:out[j]=True;i-=1;j-=1
    else:
        i=j=0
        while i<len(c) and j<len(r):
            diff=int(c[i])-int(r[j])
            if diff< -tol:i+=1
            elif diff>tol:j+=1
            else:out[j]=True;i+=1;j+=1
    return out

def nearest(c,r):
    c,r=clock(c),clock(r)
    if not len(c):return np.full(len(r),np.iinfo(np.int64).max,np.int64)
    i=np.searchsorted(c,r);return np.minimum(np.abs(r-c[np.clip(i,0,len(c)-1)]),np.abs(r-c[np.clip(i-1,0,len(c)-1)]))

def distance_bins(d,mask):
    d=np.asarray(d);mask=np.asarray(mask,bool);need(d.shape==mask.shape,'distance mask')
    return [int((mask&m).sum()) for m in (d<=480,(d>480)&(d<=720),(d>720)&(d<=1440),d>1440)]

def runs(r):
    r=clock(r);gap=np.diff(r);valid=(gap>=720)&(gap<=2880);out=[];i=0
    while i<len(valid):
        if not valid[i]:i+=1;continue
        j=i+1
        while j<len(valid)and valid[j]:j+=1
        if j-i>=2:out.append((i,j+1))
        i=j
    return out

def count(mask,v):return int((mask&v).sum())

def features(c,r,weak,duration):
    c,r=clock(c),clock(r);need(len(r)>0 and r[-1]<duration and (not len(c)or c[-1]<duration),'decoded clock')
    weak=np.asarray(weak,bool);need(weak.shape==r.shape,'frozen weak proxy')
    rr=runs(r);fast=np.zeros(len(r),bool);endpoint=fast.copy()
    for a,b in rr:fast[a:b]=True;endpoint[b-1]=True
    reentry=weak & np.r_[False,(np.diff(r)>=720)&(np.diff(r)<=2880)]
    final=r>=max(0,r[-1]-5*24000);d=nearest(c,r);far=nearest(r,c)>1440
    out=dict(candidates=len(c),refs=len(r),fast_rows=int(fast.sum()),weak_rows=int(weak.sum()),weak_reentry_rows=int(reentry.sum()),rapid_runs=len(rr),rapid_endpoints=int(endpoint.sum()),final5s_ref_rows=int(final.sum()),distance=distance_bins(d,np.ones(len(r),bool)),far_candidate_count=int(far.sum()),far_post_last_ref_candidates=int((far&(c>r[-1]+1440)).sum()))
    out['tol']={}
    for ms in (20,30):
        f=matched(c,r,ms*24);b=matched(c,r,ms*24,True);need(f.sum()==b.sum(),'greedy max cardinality agrees directions')
        out['tol'][str(ms)]=dict(cardinality=int(f.sum()),isolated=int((d>ms*24).sum()),competition_unmatched=int((~f&(d<=ms*24)).sum()),forward_reverse_disagree=int((f!=b).sum()),directions=[dict(fast_hit=count(v,fast),weak_hit=count(v,weak),weak_reentry_hit=count(v,reentry),complete_rapid_runs=sum(bool(v[a:z].all()) for a,z in rr),rapid_endpoint_hit=count(v,endpoint),final5s_ref_hit=count(v,final)) for v in (f,b)])
    return out

def retention(c,r,a,tol):
    out=[]
    for rev in (False,True):
        old=matched(a,r,tol,rev);new=matched(c,r,tol,rev)
        keep=count(old,new);lost=count(old,~new);gain=count(~old,new)
        need(keep+lost==old.sum()and keep+gain==new.sum(),'retention arithmetic')
        out.append(dict(old_hit=int(old.sum()),kept=keep,lost=lost,gained=gain,net=gain-lost))
    return out

def attribution(arms,r):
    # Disjoint baseline isolation bins, with non-exclusive evidence masks explicitly separate.
    r=clock(r);a=arms['A'];d=nearest(a['natural'],r);isolate=d>480
    raw=nearest(a['raw'],r)<=480;braw=nearest(arms['B']['raw'],r)<=480
    ps={k:nearest(arms[k]['supported'],r)<=480 for k in ('C','D')}
    q=dict(A_no_edge=int(isolate.sum()),A_no_edge_distance=distance_bins(d,isolate),A_isolated_raw_edge=count(isolate,raw),A_isolated_no_raw_edge=count(isolate,~raw),A_no_raw_edge_B_raw_edge=count(isolate&~raw,braw),A_no_A_or_B_raw_C_supported_edge=count(isolate&~raw&~braw,ps['C']),A_no_A_or_B_raw_D_supported_edge=count(isolate&~raw&~braw,ps['D']))
    q['nonexclusive_original_isolates_with_new_edge']={k:{store:count(isolate,nearest(x[store],r)<=480)for store in ('natural','matched','raw','base','supported')}for k,x in arms.items()}
    q['nonexclusive_original_isolates_newly_matched']={k:{store:[count(isolate,matched(x[store],r,480,rev))for rev in (False,True)]for store in ('natural','matched')}for k,x in arms.items()}
    return q
