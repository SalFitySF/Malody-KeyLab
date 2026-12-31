"""Generic fixed-state Pareto action-probability transport for ordinary 4K.

Private research module: no songs, data, checkpoint, paths or trained parameters.
The caller supplies exact frozen A0 legal options and p0 probabilities and history.
Do not expand legal options or normalize a truncated set. This module does not
certify whole-trajectory risk reduction, musicality, accessibility or difficulty.
"""
import numpy as np

def require(condition, message):
    if not condition:
        raise ValueError(message)

def fixed_context_alpha(previous_global_gap_ms, current_width):
    """335m R: only four rapid width contexts enabled; otherwise return 0."""
    require(current_width in (1,2,3,4),"ordinary 4K current width")
    if previous_global_gap_ms is None:
        return 0.0
    require(previous_global_gap_ms > 0,"strictly increasing row clock")
    return 1.0 if previous_global_gap_ms < 80 else 0.0

def hand_width(action, hand):
    return (int(action)&(3<<(2*hand))).bit_count()

def risk_vector(action, time_ms, previous_press_ms, previous_hand_rows,
                previous_was_hold, previous_lane_end_ms):
    """Caller supplies state BEFORE this action (not teacher state at inference).
    previous_hand_rows entries are None or (time, own head count), and persist
    when only the opposite hand is active. Release equality is counted as a
    risk if upstream legality permits it; it is never made legal by this helper.
    """
    require(1<=action<=15 and all(len(v)==n for v,n in
          ((previous_press_ms,4),(previous_hand_rows,2),(previous_was_hold,4),(previous_lane_end_ms,4))),"state shape")
    lanes=[j for j in range(4)if action&(1<<j)]
    age=[time_ms-previous_press_ms[j]if previous_press_ms[j]is not None else float("inf")for j in lanes]
    r1=sum(x<50 for x in age);r2=sum(x<80 for x in age)
    r3=sum(hand_width(action,k)>0 and previous_hand_rows[k]is not None
           and time_ms-previous_hand_rows[k][0]<80
           and hand_width(action,k)!=previous_hand_rows[k][1]for k in(0,1))
    r4=sum(bool(previous_was_hold[j]) and 0<=time_ms-previous_lane_end_ms[j]<65 for j in lanes)
    return (r1,r2,r3,r4)

def pareto_transport(p0, risks):
    """Identical simultaneous strict-Pareto transfer algebra to the 335m fit/eval.
    p0 is the exact normalized probability over the complete current legal set.
    Zero-mass dominator alternatives retain their original source probability.
    """
    p0=np.asarray(p0,dtype=np.float64)
    require(p0.ndim==1 and 1<=len(p0)<=6 and len(risks)==len(p0),"ordinary legal option set size")
    require(np.isfinite(p0).all()and np.all(p0>=0)and abs(float(p0.sum())-1)<1e-10,"p0 normalization")
    require(all(len(r)==4 and all(int(x)==x and x>=0 for x in r)for r in risks),"exact nonnegative integer risks")
    out=np.zeros_like(p0);moved=0.;dominated=0
    for i,r in enumerate(risks):
        alt=[j for j,s in enumerate(risks)if all(x<=y for x,y in zip(s,r))and any(x<y for x,y in zip(s,r))]
        den=float(sum(p0[j]for j in alt))
        if alt:dominated+=1
        if not alt or den<=0:out[i]+=p0[i]
        else:
            for j in alt:out[j]+=p0[i]*p0[j]/den
            moved+=float(p0[i])
    require(np.isfinite(out).all()and np.all(out>=0)and abs(float(out.sum())-1)<1e-10,"p1 normalization")
    require(all(float(out@risk)<=float(p0@risk)+1e-10 for risk in np.array(risks).T),"fixed-state risk expectation")
    return out,{"strict_dominated_actions":dominated,"transport_probability_mass":moved}

def fixed_rule_probabilities(p0,risks,previous_global_gap_ms,current_width):
    alpha=fixed_context_alpha(previous_global_gap_ms,current_width)
    p0=np.asarray(p0,dtype=np.float64)
    if alpha==0.0:
        require(p0.ndim==1 and 1<=len(p0)<=6 and len(risks)==len(p0)
                and np.isfinite(p0).all() and np.all(p0>=0)
                and abs(float(p0.sum())-1)<1e-10,"legal p0")
        return p0.copy(),{"strict_dominated_actions":0,"transport_probability_mass":0.0,"alpha":0.0}
    p1,meta=pareto_transport(p0,risks)
    return (1-alpha)*p0+alpha*p1,{**meta,"alpha":alpha}

def sample_with_frozen_draw(probabilities,legal_actions,uniform_draw):
    """Use the exact original row ordinal draw. The rule does not draw RNG."""
    p=np.asarray(probabilities,dtype=np.float64)
    require(len(legal_actions)==len(p)and 0<=uniform_draw<1,"probabilities and supplied draw")
    require(len(set(legal_actions))==len(p)and np.all(p>=0)and abs(float(p.sum())-1)<1e-10,"legal options and normalized p")
    idx=min(len(p)-1,int(np.searchsorted(np.cumsum(p),uniform_draw,side="right")))
    return legal_actions[idx]

def self_test():
    p=np.array([.4,.4,.2])
    risks=[(1,2,1,0),(0,1,1,0),(1,2,0,0)]
    q,m=pareto_transport(p,risks)
    assert np.allclose(q,[0.,2/3,1/3]) and abs(m["transport_probability_mass"]-.4)<1e-12
    q,m=pareto_transport(np.array([1.,0.]),[(1,1,1,1),(0,0,0,0)])
    assert np.array_equal(q,np.array([1.,0.])) and m["transport_probability_mass"]==0
    q,m=fixed_rule_probabilities(np.array([1.]),[(1,1,1,1)],40,4)
    assert np.array_equal(q,np.array([1.])) and m["transport_probability_mass"]==0 # one W4 action
    q,m=fixed_rule_probabilities(p,risks,80,1);assert np.array_equal(q,p)and m["alpha"]==0
    assert fixed_context_alpha(79,3)==1 and fixed_context_alpha(None,2)==0
    assert risk_vector(3,100,[60,30,None,None],[(60,1),None],[False]*4,[60,30,0,0])==(1,2,1,0)
    assert risk_vector(1,100,[0,None,None,None],[None,None],[True,False,False,False],[100,0,0,0])==(0,0,0,1)
    assert sample_with_frozen_draw([0.,1.],[1,2],0.)==2
    return 8

if __name__=="__main__":
    print("R module synthetic contracts passed:",self_test())

