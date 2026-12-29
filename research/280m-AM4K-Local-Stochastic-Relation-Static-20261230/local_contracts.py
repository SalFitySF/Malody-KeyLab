from fractions import Fraction as Q
import local_policy as p
def check(v):
    if not v:raise AssertionError('fixture')
def geom(ms,times=None,holds=None):
    times=times or [i*80 for i in range(len(ms))];holds=holds or {};ends=[-10**9]*4;g=[]
    for i,(m,t)in enumerate(zip(ms,times)):
        hd=tuple(sorted(holds.get(i,())));f=sum(1<<l for l,e in hd);busy=sum(1<<l for l,e in enumerate(ends)if e>t)
        g.append((t,m.bit_count(),hd,busy,f))
        for l,e in hd:ends[l]=e
    return g,[p.legal_opts(g,i)for i in range(len(g))],[Q(t,400)for t in times]
def test():
    check(p.windows([(0,5),(8,14),(20,23)])==((0,4,5),(8,12,14),(12,14,14),(20,23,23)))
    check(p.horizon([Q(i,4)for i in range(20)],4,8)==12 and p.horizon([Q(i,4)for i in range(20)],4,16)==16)
    g,o,b=geom([1,2,4,8]);check(not p.compatible(g,[1,2],[4,8],{},0,2)['ok'] and p.compatible(g,[1,2],[2,1],{},0,2)['ok'])
    check(not p.compatible(g,[1,2],[2,1],{0:1},0,2)['ok'] and not p.compatible(g,[1,2],[1,2],{},0,2)['ok'])
    # Three/four heads necessarily repeated; equal mandatory geometry is not counted as optional.
    g,o,b=geom([7,15,7],times=[0,40,80]);z=p.risk_compare(g,o,b,[],0,3,[7,15,7],[7,15,7]);check(z['ok'] and z['X']['global_min']['press_lt65']>0 and z['X']['global_excess']['press_lt65']>=0)
    # Distinct ordinary-tap from release and zero-tail, true overlap invalid.
    g,o,b=geom([1,2,1,2],times=[0,50,100,160],holds={0:((0,100),)});z=p.risk_compare(g,o,b,[1],1,3,[2,2,1],[2,1,2]);check(not z['ok'] and 'new_zero_tail_rehead' in z['reasons'])
    z=p.risk_compare(g,o,b,[1],1,3,[2,2,1],[1,2,2]);check(not z['ok'] and z['reasons'][0].startswith('geometry:'))
    g,o,b=geom([1,1,1,4],times=[0,80,160,240]);z=p.risk_compare(g,o,b,[],0,3,[1,1,1,4],[1,2,1,4]);check(not z['ok'] and 'strict_single_tap_motif_lost'in z['reasons'])
    g,o,b=geom([1,2,4,8]);z=p.risk_compare(g,o,b,[],0,3,[1,2,4,8],[2,1,4,8]);check(not z['ok'] and 'strict_single_tap_motif_lost'in z['reasons'])
    # Same hand pattern determines the old strict single alternation truth.
    for x in (1,2):
        for y in (4,8):
            for q in (1,2):check(p.hands(x)==p.hands(q) and p.hands(x)!=p.hands(y))
    # Future continuation pressure: candidate local hand heads unchanged, later same-finger repeat worsens.
    g,o,b=geom([1,2,4,8,1],times=[0,80,160,200,240]);z=p.risk_compare(g,o,b,[],0,2,[1,2,4,8,1],[2,1,4,4,1]);check(not z['ok'] and ('global_optional_press_lt65'in z['reasons']or 'peak_finger_2beat'in z['reasons']))
    # Future true free-recovery counterexample; local same hand counts, later left hand interrupts old gap.
    g,o,b=geom([1,2,4,8,4,1],times=[0,80,220,500,640,800]);z=p.risk_compare(g,o,b,[],0,2,[1,2,4,8,4,1],[2,1,4,2,4,1]);check(not z['ok'] and any('recovery' in r for r in z['reasons']))
    import math
    check(p.prob(0)==p.prob(-5)==0 and p.prob(1)==.5*math.tanh(.5) and p.prob(1,.25)==.25*math.tanh(.5))
    check(not p.is_nonmirror([1,4,2,8],[2,8,1,4])and not p.is_nonmirror([1,4,2,8],[8,2,4,1])and p.is_nonmirror([1,4,1,4],[1,4,2,4]))
    fam={f:{'supported':True}for f in p.FAMILIES};base={f+'|'+str(n):float(i+n/10)for i,f in enumerate(p.FAMILIES)for n in (1,2,3)};base['NONE|1']=99.
    prior={'global':{'log_ratio':base},'layers':{'low|3':{'log_ratio':base.copy()}},'family_support':fam};sh=p.shuffle_prior(prior)
    check(sh['global']['log_ratio']['NONE|1']==99. and all(sh['global']['log_ratio'][f+'|1']!=base[f+'|1']for f in p.FAMILIES)and sorted(sh['global']['log_ratio'].values())==sorted(base.values())and prior['global']['log_ratio']==base)
    print('14 artificial local geometry, motor, horizon and stochastic control contracts')
if __name__=='__main__':test()
