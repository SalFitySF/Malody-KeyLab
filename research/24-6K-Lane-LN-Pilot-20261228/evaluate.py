"""Teacher-forced scoring and separate autoregressive diagnostics. No raw note sequences saved."""
import collections,math,random,statistics
from model import *
def b(x):return -math.log2(max(x,1e-300))
def ratio(x,y):return x/y if y else None
def pct(s,p):
 a=sorted(s);return a[round((len(a)-1)*p)]
def medianrep(p,reps):
 z=0
 for x,r in zip(p,reps):
  z+=x
  if z>=.5:return r
 return reps[-1]
class Profile:
 def __init__(self):self.c=collections.Counter();self.hh=[collections.Counter() for _ in range(3)]
 def reset(self):
  self.q=[collections.deque() for _ in range(3)];self.rolling=[[0,0] for _ in range(3)]
 def update(self,t,notes,st):
  m=sum(1<<c for c,n in notes);L,R=BITS[m&7],BITS[m>>3];d=self.c
  d['grid']+=1;d['suppressed']+=int(not m);d['rows']+=int(bool(m));d['heads']+=len(notes)
  d['ln']+=sum(n>0 for c,n in notes);d['long']+=sum(n>=500 for c,n in notes)
  d['hold_at_next_event']+=int(bool(st.occupied(t)));d['violations']+=int(bool(st.occupied(t)&m))
  for x,w in [('single',1),('double',2),('triple',3),('fourplus',4)]:
   d[x]+=int(len(notes)>=4 if w==4 else len(notes)==w)
  d['left13']+=int((m&5)==5);d['right46']+=int((m&40)==40);d['single_hand']+=int(bool(m) and (not L or not R))
  for i,w in enumerate((500,1000,4000)):
   q,rl=self.q[i],self.rolling[i]
   while q and q[0][0]<=t-w:
    _,l,r=q.popleft();rl[0]-=l;rl[1]-=r
   q.append((t,L,R));rl[0]+=L;rl[1]+=R
   val=max(rl) if i==1 else sum(rl);self.hh[i][val]+=1
 def report(self):
  c=self.c
  def quant(h,q):
   thresh=q*sum(h.values());run=0
   for val,n in sorted(h.items()):
    run+=n
    if run>=thresh:return val
   return 0
  return {**{n+'_per_emitted_row':ratio(c[n],c['rows']) for n in ('single','double','triple','fourplus','left13','right46','single_hand')},
          'ln_per_head':ratio(c['ln'],c['heads']),'ln500_per_head':ratio(c['long'],c['heads']),
          'with_active_hold_per_grid_row':ratio(c['hold_at_next_event'],c['grid']),'suppressed_per_grid_row':ratio(c['suppressed'],c['grid']),
          'p95_heads_in_preceding_500ms':quant(self.hh[0],.95),'p95_peak_hand_in_preceding_1s':quant(self.hh[1],.95),
          'p95_heads_in_preceding_4s':quant(self.hh[2],.95),'collision_count':c['violations']}
def evaluate(model,old,charts):
 groups={};rollheads={};truthheads={};total=collections.Counter()
 p0=model.lane.prob(('all',));qh=model.hold.prob(('all',));qd=model.dur.prob(('all',))
 dr0=medianrep(qd,model.reps)
 for i,(r,rows) in enumerate(charts,1):
  g=r['song_group'];k=groups.setdefault(g,collections.Counter());k['charts']+=1
  ref=truthheads.setdefault(g,Profile());roll=rollheads.setdefault(g,Profile())
  ref.reset();roll.reset();st=State();sim=State()
  rng=random.Random(int(r['chart_sha256'][:16],16)^671926) # reproducible draw; identity is NOT an input to probabilities
  for t,bp,notes in rows:
   v=st.view(t,bp);occ=v[7];m=sum(1<<c for c,n in notes);wid=len(notes);p=model.lane.prob(lane_keys(v))
   po=old.prob(v[0],v[2]);cand=legalize(p,occ);oldp=legalize(po,occ);freq=legalize(p0,occ)
   if cand[m]<=0 or oldp[m]<=0:raise ValueError('unexpected impossible observed label')
   neg=legalize(model.lane.prob(lane_keys(st.view(t,bp,flip=True))),occ)
   same=legalize(model.lane.prob(('all',lane_keys(v)[1],lane_keys(v)[2])),occ)
   k['rows']+=1;k['lane_model']+=b(cand[m]);k['lane_old']+=b(oldp[m]);k['lane_freq']+=b(freq[m])
   k['lane_mirror']+=b(neg[m]);k['lane_short_context']+=b(same[m])
   cls='single' if wid==1 else 'double' if wid==2 else 'triple' if wid==3 else 'fourplus'
   k['row_'+cls]+=1;k['model_'+cls]+=b(cand[m]);k['old_'+cls]+=b(oldp[m])
   k['legal_top1_model']+=int(cand[m]==max(cand));k['legal_top1_old']+=int(oldp[m]==max(oldp))
   k['occupied_rows']+=bool(occ);k['equal_release_rows']+=int(any(e==t and st.was[c] for c,e in enumerate(st.ends)))
   if occ:
    k['unconstrained_illegal_mass']+=sum(p[j-1] for j in range(1,64) if j&occ)
   for c,n in notes:
    ht=hold_keys(st,t,v,m,c);q=model.hold.prob(ht);y=int(n>0)
    k['heads']+=1;k['hold_model']+=b(q[y]);k['hold_freq']+=b(qh[y]);k['ln']+=y
    for typ,score in [('model',q[1]),('freq',qh[1])]:
     pr=int(score>=.5);k[typ+'_tp']+=int(pr and y);k[typ+'_fp']+=int(pr and not y);k[typ+'_fn']+=int(not pr and y)
    if y:
     idx=bucket(n);h=model.dur.prob(ht);k['dur_model']+=b(h[idx]);k['dur_freq']+=b(qd[idx])
     k['mae_model']+=abs(n-medianrep(h,model.reps));k['mae_freq']+=abs(n-dr0)
   ref.update(t,notes,st);st.advance(t,notes)
   sampled=model.sample(sim,t,bp,rng)
   roll.update(t,sampled,sim);sim.advance(t,sampled)
  if i%15==0:print('validation',i,'/ 57',flush=True)
 primary=('lane_model','lane_old','lane_freq','hold_model','hold_freq','dur_model','dur_freq')
 pairs=[('lane_model','lane_old'),('lane_model','lane_freq'),('hold_model','hold_freq'),('dur_model','dur_freq'),('lane_model','lane_short_context'),('lane_model','lane_mirror')]
 ag={};allg=[]
 for g,k in sorted(groups.items()):
  total.update(k)
  p={key:ratio(k[key],k['rows' if key.startswith('lane') else 'heads' if key.startswith('hold') else 'ln']) for key in primary}
  p.update({key:ratio(k[key],k['rows']) for key in ('lane_mirror','lane_short_context','legal_top1_model','legal_top1_old')})
  p.update({key:ratio(k[key],k['ln']) for key in ('mae_model','mae_freq')})
  p['illegal_mass_before_mask_given_occupied']=ratio(k['unconstrained_illegal_mass'],k['occupied_rows'])
  for name in ('model','freq'):
   tp,fp,fn=[k[name+'_'+x] for x in ('tp','fp','fn')]
   p['ln_f1_'+name]=2*tp/(2*tp+fp+fn) if k['ln'] else None
  for typ in ('single','double','triple','fourplus'):
   for mname in ('model','old'):
    p['lane_'+typ+'_'+mname]=ratio(k[mname+'_'+typ],k['row_'+typ])
  ag[g]=p
  allg.append({'group_id':g,'charts':k['charts'],'rows':k['rows'],'heads':k['heads'],'ln_heads':k['ln'],
               'scores':p,'reference_profile':truthheads[g].report(),'rollout_profile':rollheads[g].report()})
 def mean(xs):
  ys=[x for x in xs if x is not None];return statistics.fmean(ys) if ys else None
 aggregate={j:mean(p[j] for p in ag.values()) for j in next(iter(ag.values()))}
 paired={}
 for a,c in pairs:
  vals=[p[a]-p[c] for p in ag.values() if p[a] is not None and p[c] is not None];N=len(vals)
  rr=random.Random(8996);bs=[statistics.fmean(rr.choices(vals,k=N)) for _ in range(2500)]
  paired[a+'__vs__'+c]={'candidate_better_groups':sum(x<0 for x in vals),'groups':N,'mean_difference_bits':mean(vals),
                        'group_bootstrap_95pct_descriptive':[pct(bs,.025),pct(bs,.975)]}
 def profile_macro(which):
  key=which+'_profile';return {j:mean(g[key][j] for g in allg) for j in allg[0][key]}
 return {'counts':{**{k:total[k] for k in ('charts','rows','heads','ln','occupied_rows','equal_release_rows')},'groups':len(groups),'duration_groups':sum(v['ln']>0 for v in groups.values()),'rollout_rows_skipped':sum(v.c['suppressed'] for v in rollheads.values()),'rollout_collisions':sum(v.c['violations'] for v in rollheads.values()),'source_collisions':sum(v.c['violations'] for v in truthheads.values())},
 'macro':{'primary_bits':{k:aggregate[k] for k in primary},'secondary':{k:v for k,v in aggregate.items() if k not in primary},
          'profiles':{'reference':profile_macro('reference'),'sampled_given_real_timing':profile_macro('rollout')}},
 'paired_wins':paired,'per_group':allg}
