from fractions import Fraction as Q
from itertools import product
import relation_core as c
def check(v):
    if not v:raise AssertionError('fixture')
def make(width,fixed=None,holding=None,times=None):
    fixed=fixed or [0]*len(width);holding=holding or [0]*len(width);times=times or [80*k for k in range(len(width))]
    g=[(t,w,tuple((l,t+30)for l in range(4)if f&(1<<l)),b,f)for t,w,f,b in zip(times,width,fixed,holding)]
    opts=[tuple(z for z in range(1,16)if z.bit_count()==w and not z&b and z&f==f)for w,b,f in zip(width,holding,fixed)]
    return c.precompute(g,opts,[Q(t,400)for t in times],[(0,len(g))])
def tt(pl,ms):return c.tokens(pl,ms,0)
def test():
    p=make([3,3,3]); a=tt(p,[7,11,13]);check(p['tables'][2]['broad_min']==1 and a[-1]!='broad_tap')
    check(tt(p,[7,7,7])[-1]=='broad_tap')
    p=make([4,3,4]);check(p['tables'][2]['broad_min']==3 and tt(p,[15,7,15])[-1]=='UNKNOWN')
    p=make([2,1,2]);check(tt(p,[3,1,5])[-1]=='broad_tap')
    p=make([2,2,2]);check(tt(p,[3,5,9])[-1]=='broad_tap' and tt(p,[3,6,12])[-1]=='multi_anchor')
    p=make([1,1,1]);check(tt(p,[1,1,1])[-1]!='broad_tap' and tt(p,[1,2,4])[-1]=='stair' and tt(p,[1,4,2])[-1]=='alternate')
    p=make([2,2,2],[1,0,0]);check(tt(p,[3,5,9])[-1]!='broad_tap' and tt(p,[3,5,9])[-1]=='multi_anchor')
    p=make([1,1,1],[1,0,0]);check(tt(p,[1,2,4])[-1]=='UNKNOWN')
    p=make([2,2,2],times=[0,20,90]);check(tt(p,[3,5,9])[-1]!='broad_tap')
    p=make([2,2,2,2,2]);seq=tt(p,[3,3,3,3,3]);ss=c.segments(seq);check(sum(f=='broad_tap'for f,n,a,b in ss)==1 and any(f=='broad_tap'and n==3 for f,n,a,b in ss))
    check(c.segments(('broad_tap','broad_tap','UNKNOWN','broad_tap','NONE','NONE'))==(('broad_tap',2,0,2),('broad_tap',1,3,4),('NONE',2,4,6)))
    for wid in product(range(1,5),repeat=3):
        p=make(list(wid));t=p['tables'][2]
        for m in product(*p['legal']):
            z=tt(p,m)[-1]
            check(z=='UNKNOWN' or z=='NONE' or z in t['opportunities'])
    def co(a,b,k=1):
        return dict(counts={'low|3':{'broad_tap|1':a*k,'NONE|1':b*k}})
    records=[dict(mother=str(i),author=co(8,2),a0=co(2,8))for i in range(5)]
    a=c.fit_prior(records);check(a['family_support']['broad_tap']['supported'] and not a['all_families_supported'])
    b=c.fit_prior(records+[dict(mother='0',author=co(8,2,1000),a0=co(2,8,1000))])
    check(a['global']['author']==b['global']['author'] and a['global']['a0']==b['global']['a0'])
    check('low|3' in a['layers'] and 'high|8+' not in a['layers'] and c.segment_weight(a,'broad_tap',1,'high|8+')==c.segment_weight(a,'broad_tap',1,'low|3'))
    check(c.segment_weight(a,'stair',1,'low|3')==0 and c.segment_weight(a,'UNKNOWN',1,'low|3')==0 and all(abs(v)<=1.5 for v in a['global']['log_ratio'].values()))
    check(not c.fit_prior(records[:4])['family_support']['broad_tap']['supported'])
    check(not b['family_support']['broad_tap']['supported'] and b['family_support']['broad_tap']['top_mother_fraction']>.90)
    missing=records[:4]+[dict(mother='4',author=co(800,2),a0=dict(counts={}))]
    m=c.fit_prior(missing);check(m['family_support']['broad_tap']['common_author_a0_mothers']==4 and not m['family_support']['broad_tap']['supported'])
    for v in (records,records[:4],records+[dict(mother='0',author=co(8,2,1000),a0=co(2,8,1000))],missing):
        s=c.support_only(v);q=c.fit_prior(v);check(s['family_support']==q['family_support'] and s['all_families_supported']==q['all_families_supported'] and s['common_global_mothers']==q['global']['mothers'])
    oldlog=c.log
    try:
        c.log=lambda *args: (_ for _ in ()).throw(AssertionError('fit forbidden during support-only'))
        check(not c.support_only(missing)['all_families_supported'])
        check(c.support_only(records)['family_support']['broad_tap']['supported'])
    finally:c.log=oldlog
    print('18 nonmusic geometry/segment/prior contracts including support-only no ratio, exhaustive all widths 1..4')
if __name__=='__main__':test()
