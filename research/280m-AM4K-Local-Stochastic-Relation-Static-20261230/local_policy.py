"""Local one-shot stochastic relation controls. Pure geometry only; no I/O."""
from collections import Counter
from copy import deepcopy
from bisect import bisect_left,bisect_right
from fractions import Fraction as Q
import math
FAMILIES=('broad_tap','multi_anchor','stair','alternate')
CATEGORIES=('press_lt65','press_65_100','release_lt65','release_eq0')
HANDS=(3,12)
def need(q,msg):
    if not q:raise ValueError(msg)
def windows(runs):
    """Return (start,end,run_end) row-index intervals. Full chunks 4, tail 2/3."""
    out=[];prev=-1
    for a,b in runs:
        need(isinstance(a,int) and isinstance(b,int) and 0<=a<b and a>=prev,'ordered disjoint fast runs')
        prev=b
        for k in range(a,b,4):
            j=min(k+4,b)
            if j-k>=2:out.append((k,j,b))
    return tuple(out)
def horizon(beats,b,run_end):
    """Exclusive suffix endpoint: include first row >=2 beats after last changed row,
    at least through the original fast run end. If track is shorter, observe to its end.
    """
    need(0<b<=run_end<=len(beats),'window/horizon')
    need(all(x<y for x,y in zip(beats,beats[1:])),'strict beat clock')
    return min(len(beats),max(run_end,bisect_left(beats,beats[b-1]+2)+1))
def hands(z):
    return tuple((int(z)&h).bit_count()for h in HANDS)
def is_legal(g,i,z):
    t,w,hold,busy,fixed=g[i]
    return isinstance(z,int) and 1<=z<=15 and z.bit_count()==w and not z&busy and z&fixed==fixed
def legal_opts(g,i):
    return tuple(z for z in range(1,16)if is_legal(g,i,z))
def compatible(g,X,Y,anchor,a,b):
    """X/Y local window only. Reject differences in known geometry, A0 strict anchors,
    or per-row left/right head distribution. The all-identical candidate abstains.
    """
    need(0<=a<b<=len(g)and len(X)==len(Y)==b-a,'exact local window length')
    rs=[];changed=0
    for i,x,y in zip(range(a,b),X,Y):
        x=int(x);y=int(y)
        if not is_legal(g,i,x) or not is_legal(g,i,y):rs.append('illegal_row:'+str(i))
        if i in anchor and (x!=int(anchor[i])or y!=int(anchor[i])):rs.append('strict_A0_anchor:'+str(i))
        if hands(x)!=hands(y):rs.append('left_right_head_change:'+str(i))
        changed+=x!=y
    if not changed:rs.append('identical_paths')
    return dict(ok=not rs,reasons=rs,changed_rows=changed)
def _is_fast(t0,t1,b0,b1):
    dt=t1-t0;db=b1-b0
    return dt<=100 or (dt<=200 and db<=Q(55,100))
def _cadence(a,b,da,db):
    return 25<=min(a,b)and max(a,b)<=200 and (Q(max(a,b),min(a,b))<=Q(5,4)or max(da,db)<=Q(5,4)*min(da,db))
def _strict(g,beats,masks,a,h):
    """Shape tokens on endpoints in observed suffix; may straddle prefix/fast-run boundary."""
    out=set()
    for i in range(max(1,a),h):
        if not all(g[k][1]==1 and not g[k][2] for k in (i-1,i)):continue
        dt=g[i][0]-g[i-1][0]
        if 0<dt<=100 and masks[i]==masks[i-1]:out.add((i,'single_short_repeat'))
    for i in range(max(2,a),h):
        if not all(g[k][1]==1 and not g[k][2] for k in (i-2,i-1,i)):continue
        ts=[g[k][0]for k in (i-2,i-1,i)];bs=beats[i-2:i+1]
        if not all(_is_fast(ts[k],ts[k+1],bs[k],bs[k+1])for k in (0,1)):continue
        lanes=[int(masks[k]).bit_length()-1 for k in (i-2,i-1,i)]
        dx=lanes[1]-lanes[0];dy=lanes[2]-lanes[1]
        if dx==dy and abs(dx)==1:out.add((i,'strict_stair'))
        if lanes[0]==lanes[1]==lanes[2]and _cadence(ts[1]-ts[0],ts[2]-ts[1],bs[1]-bs[0],bs[2]-bs[1]):out.add((i,'strict_jack'))
    return out
def _free_intervals(events,start,end):
    """Real hand idle intervals using distinct head point and held duration events.
    Head points split open intervals; known hold ends occupy up to but not past release.
    """
    need(end>=start,'ordered evaluation range')
    ev=sorted((max(start,a),min(end,b))for a,b in events if b>=start and a<=end)
    pos=start;out=[]
    for a,b in ev:
        if a>pos:out.append((pos,a))
        pos=max(pos,b)
    if end>pos:out.append((pos,end))
    return tuple(out)
def _simulate(g,opts,beats,masks,a,h):
    need(len(masks)==h and 0<=a<h<=len(g) and len(opts)==len(g)==len(beats),'exact full prefix + suffix')
    last=[None]*4;tail=[None]*4;was_hold=[False]*4;hand_events=[[],[]]
    raw={k:[0,0]for k in CATEGORIES};mandatory={k:[0,0]for k in CATEGORIES};excess={k:[0,0]for k in CATEGORIES}
    global_raw=Counter();global_min=Counter();global_ex=Counter()
    fingers=[[]for _ in range(4)];peak_f=[0]*4;peak_h=[0]*2;sum_h=[0]*2;heads_h=[[],[]]
    old_peak_h=[0]*2
    for i in range(h):
        t,w,hold,busy,fixed=g[i];z=int(masks[i]);base=legal_opts(g,i)
        need(set(map(int,opts[i]))==set(base)and z in base,'complete legal known options')
        hd=dict(hold);need(sum(1<<l for l in hd)==fixed and all(e>t for e in hd.values()),'known fixed LN starts and tails')
        actual_busy=sum(1<<l for l in range(4)if was_hold[l]and tail[l] is not None and tail[l]>t)
        need(actual_busy==busy and not z&actual_busy,'actual prefix hold occupancy / no held-head collision')
        cats={k:0 for k in CATEGORIES}
        for la in range(4):
            if last[la] is None:continue
            if was_hold[la]:
                d=t-tail[la]
                if 0<=d<65:
                    cats['release_lt65']|=1<<la
                    if d==0:cats['release_eq0']|=1<<la
            else:
                d=t-last[la]
                if 0<=d<65:cats['press_lt65']|=1<<la
                elif 65<=d<100:cats['press_65_100']|=1<<la
        if i>=a:
            for key,flag in cats.items():
                # ordinary taps only: remove each exact current LN head from both actual and all legal options.
                mask=flag&~fixed
                nn=(z&mask).bit_count();mn=min((v&mask).bit_count()for v in base)
                need(nn>=mn,'actual >= exact global minimum')
                global_raw[key]+=nn;global_min[key]+=mn;global_ex[key]+=nn-mn
                for k,H in enumerate(HANDS):
                    q=mask&H;na=(z&q).bit_count();mi=min((v&q).bit_count()for v in base)
                    need(na>=mi,'actual >= exact hand minimum')
                    raw[key][k]+=na;mandatory[key][k]+=mi;excess[key][k]+=na-mi
        for la in range(4):
            if z>>la&1:
                last[la]=t;was_hold[la]=la in hd;tail[la]=hd.get(la)
                hand_events[la//2].append((t,hd.get(la,t)));fingers[la].append(beats[i]);heads_h[la//2].append(beats[i])
        # No future look-ahead in state. Rolling last two beats [b-2,b] includes all heads at current row.
        for k in range(2):
            nn=len(heads_h[k])-bisect_left(heads_h[k],beats[i]-2)
            if i>=a:peak_h[k]=max(peak_h[k],nn);sum_h[k]+=nn
            else:old_peak_h[k]=max(old_peak_h[k],nn)
        if i>=a:
            for k in range(4):peak_f[k]=max(peak_f[k],len(fingers[k])-bisect_left(fingers[k],beats[i]-2))
    # Physical free time over observation window, including hold extensions from prefix.
    start=g[a][0];end=g[h-1][0]
    intervals=[_free_intervals(v,start,end)for v in hand_events]
    rec=[]
    for v in intervals:
        # 500ms is existing descriptive true free-recovery convention, not a cap on authored pressure.
        long=[(x,y)for x,y in v if y-x>=500]
        rec.append(dict(long_intervals=long,long_count=len(long),long_ms=sum(y-x for x,y in long),total_idle_ms=sum(y-x for x,y in v),max_idle_ms=max((y-x for x,y in v),default=0)))
    return dict(raw=raw,mandatory=mandatory,excess=excess,global_raw={k:global_raw[k]for k in CATEGORIES},global_min={k:global_min[k]for k in CATEGORIES},global_excess={k:global_ex[k]for k in CATEGORIES},peak_hand_2beat=peak_h,peak_finger_2beat=peak_f,sum_rolling_hand_2beat=sum_h,baseline_prefix_peak_hand_2beat=old_peak_h,recovery=rec,strict=sorted(_strict(g,beats,masks,a,h)))
def risk_compare(g,opts,beats,prefix,a,b,Xfull,Yfull):
    """Xfull/Yfull local suffix a:h; full common actual prefix length a.
    Compare noninferior ordinary optional press/release events, exact hold legality,
    2-beat rolling load, substantial actual free recovery, strict local motifs.
    """
    need(len(prefix)==a and len(Xfull)==len(Yfull) and b<=a+len(Xfull)<=len(g),'common exact observed horizon')
    h=a+len(Xfull);need(h==len(g)or beats[h-1]>=beats[b-1]+2,'include at least 2 following beats or track end')
    x=list(map(int,prefix))+list(map(int,Xfull));y=list(map(int,prefix))+list(map(int,Yfull))
    reasons=[]
    if not all(hands(x[i])==hands(y[i])for i in range(a,b)):reasons.append('left_right_head_change_window')
    try:X=_simulate(g,opts,beats,x,a,h);Y=_simulate(g,opts,beats,y,a,h)
    except ValueError as e:return dict(ok=False,reasons=['geometry:'+str(e)],X=None,Y=None,strict_lost=[],local_relation={})
    for k in CATEGORIES:
        if Y['global_excess'][k]>X['global_excess'][k]:reasons.append('global_optional_'+k)
        for hand in range(2):
            if Y['excess'][k][hand]>X['excess'][k][hand]:reasons.append('hand_optional_'+k+':'+str(hand))
    # A zero-tail ordinary tap is preserved only if structurally unavoidable or already present:
    # added exact raw zero release is not allowed as an allegedly improved local action.
    if Y['global_raw']['release_eq0']>X['global_raw']['release_eq0']:reasons.append('new_zero_tail_rehead')
    for k in ('peak_hand_2beat','sum_rolling_hand_2beat','peak_finger_2beat'):
        if any(v>u for u,v in zip(X[k],Y[k])):reasons.append(k)
    for hand,(u,v) in enumerate(zip(X['recovery'],Y['recovery'])):
        if v['long_count']<u['long_count'] or v['long_ms']<u['long_ms'] or v['max_idle_ms']<u['max_idle_ms']:
            reasons.append('hand_free_recovery_loss:'+str(hand))
    lost=sorted(set(tuple(v)for v in X['strict'])-set(tuple(v)for v in Y['strict']))
    if lost:reasons.append('strict_single_tap_motif_lost')
    return dict(ok=not reasons,reasons=reasons,X=X,Y=Y,strict_lost=lost,local_relation=dict(changed_window_rows=sum(x[i]!=y[i]for i in range(a,b)),changed_observation_rows=sum(x[i]!=y[i]for i in range(a,h)),horizon=h,track_ended_before_two_beats=(beats[h-1]<beats[b-1]+2),same_hand_distribution_window=all(hands(x[i])==hands(y[i])for i in range(a,b))))
def prob(d,rho=.5):
    """Positive relation advantage only; fixed stochastic uptake, no tie replacement."""
    need(math.isfinite(d)and math.isfinite(rho)and 0<=rho<=1,'finite probability contract')
    return rho*max(0.,math.tanh(float(d)/2))
def is_nonmirror(X,Y):
    """Not a single sequence-wide relabel: 4 within-hand permutations and their
    global mirror compositions (conservative closure of the requested group).
    """
    need(len(X)==len(Y),'same local sequence length')
    a=tuple(map(int,X));b=tuple(map(int,Y))
    need(all(1<=z<=15 for z in a+b),'legal masks')
    for ls in (False,True):
        for rs in (False,True):
            for mirror in (False,True):
                perm=(int(ls),1-int(ls),2+int(rs),3-int(rs))
                if mirror:perm=tuple(3-v for v in perm)
                transform=lambda z:sum(1<<perm[i]for i in range(4)if z>>i&1)
                if tuple(transform(z)for z in a)==b:return False
    return True
def shuffle_prior(prior):
    """Fixed cyclic four-family derangement; retain every layer, length, and NONE.
    Relabel the whole prior distribution, including family support; never inspect data.
    """
    out=deepcopy(prior);mapping={f:FAMILIES[(i+1)%len(FAMILIES)]for i,f in enumerate(FAMILIES)}
    def changed(key):
        f,n=key.split('|');return mapping.get(f,f)+'|'+n
    layers=[out['global']]+list(out['layers'].values())
    for lay in layers:
        for k in ('author','a0','log_ratio'):
            if k in lay:lay[k]={changed(u):v for u,v in lay[k].items()}
    out['family_support']={mapping.get(k,k):v for k,v in out['family_support'].items()}
    if 'global_' in out:out['global_']=out['global']
    return out
