"""Relation token and shared-path ranking contracts. Artificial nonmusic geometry only."""
import collections,math,json
def need(v,m):
 if not v:raise ValueError(m)
def lanes(z):
 need(isinstance(z,int) and 0<z<16,'valid nonempty 4-key mask')
 return [i for i in range(4) if z&(1<<i)]
def one(z): return z.bit_count()==1
def mirror(z):return sum(1<<(3-i)for i in lanes(z))
def hand_signature(z):return int(bool(z&3))+2*int(bool(z&12))
def legal_options(w,busy,fixed):
 need(1<=w<=4 and (busy&fixed)==0 and 0<=busy<16 and 0<=fixed<16,'fixed occupancy geometry')
 out=[z for z in range(1,16)if z.bit_count()==w and not(z&busy)and z&fixed==fixed]
 need(out,'nonempty exact known-width legal options');return out
def fast_edges(times,periods):
 need(len(times)==len(periods) and all(p>0 for p in periods),'native times and periods')
 out=[]
 for i,(a,b)in enumerate(zip(times,times[1:])):
  dt=b-a;need(dt>0,'strict time order')
  # Physical and normalized dimensions are measured, never resnap or alter events.
  out.append({'fast':bool(dt<=100 or (dt<=200 and dt/periods[i]<=.55)),'rare_ultrafast':dt<25,'gap_ms':dt,'relative_to_local_beat':dt/periods[i]})
 return out
def groups(times,periods,beats):
 need(len(times)==len(beats) and all(a<b for a,b in zip(beats,beats[1:])),'absolute native beat coordinate')
 e=fast_edges(times,periods);start=0;out=[]
 for i,x in enumerate(e):
  block=math.floor(beats[i]/4);next_block=math.floor(beats[i+1]/4)
  if not x['fast'] or block!=next_block:
   if i+1-start>=3:out.append((start,i+1))
   start=i+1
 if len(times)-start>=3:out.append((start,len(times)))
 return out,e
def pair(prev,z,options):
 need(z in options,'chosen mask legal')
 p=lanes(prev);q=lanes(z);reused=(prev&z).bit_count()
 minreuse=min((prev&x).bit_count()for x in options);need(reused>=minreuse,'reuse above structural lower bound')
 s=hand_signature(prev);t=hand_signature(z)
 both_single=len(p)==len(q)==1
 delta=q[0]-p[0] if both_single else None
 return {'both_single':both_single,'single_pair':None if not both_single else ('repeat'if delta==0 else ('adjacent'if abs(delta)==1 else 'leap')),'single_signed_step':None if delta is None else (1 if delta>0 else -1 if delta<0 else 0),'single_hand_switch':None if not both_single else s!=t,'shared_lanes':reused,'mandatory_reuse_min':minreuse,'optional_reuse':reused-minreuse,'same_hand_signature':s==t,'hand_complexity_pair':tuple(sorted(((prev&3).bit_count(),(prev&12).bit_count())))+tuple(sorted(((z&3).bit_count(),(z&12).bit_count())))}
def triple(a,b,c):
 if not all(one(z) for z in (a,b,c)):
  return {'single_head_triple':False,'directional_stair':False,'short_jack3':False,'hand_alt3':False,'adjacent_reversal':False}
 x,y,z=[lanes(k)[0]for k in (a,b,c)];d=y-x;e=z-y
 return {'single_head_triple':True,'directional_stair':abs(d)==1 and e==d,'short_jack3':x==y==z,'hand_alt3':x//2==z//2!=y//2,'adjacent_reversal':abs(d)==1 and e==-d}
def summarize_path(masks,opts):
 need(len(masks)==len(opts) and all(z in o for z,o in zip(masks,opts)),'whole path exact width/occupancy')
 counts=collections.Counter()
 for i in range(1,len(masks)):
  p=pair(masks[i-1],masks[i],opts[i])
  if p['both_single']:
   counts['pair_'+p['single_pair']]+=1
   counts['pair_cross_hand']+=int(p['single_hand_switch'])
  counts['optional_reuse']+=p['optional_reuse'];counts['mandatory_reuse']+=p['mandatory_reuse_min']
 for i in range(2,len(masks)):
  t=triple(*masks[i-2:i+1])
  for k in ('directional_stair','short_jack3','hand_alt3','adjacent_reversal'):counts[k]+=int(t[k])
 return dict(counts)
def choose_pair_same_candidates(base,residual,support,coefficient):
 need(len(base)==len(residual)==len(support)>0 and all(math.isfinite(v)for v in base+residual),'finite candidate scores')
 need(coefficient>=0,'fixed nonnegative coefficient')
 # Tests a local same-history re-ranking boundary only; no real search/model or fitting.
 adjusted=[a+(coefficient*b if ok else 0.0)for a,b,ok in zip(base,residual,support)]
 a=max(range(len(base)),key=lambda i:(base[i],-i));b=max(range(len(base)),key=lambda i:(adjusted[i],-i));return a,b
def load(times,masks):
 need(len(times)==len(masks) and all(a<b for a,b in zip(times,times[1:])),'strict time')
 acc=[0.0]*4;peaks=[0.0]*4;tprev=times[0]
 for t,z in zip(times,masks):
  decay=math.exp(-(t-tprev)/8000);tprev=t
  acc=[x*decay for x in acc]
  for l in lanes(z):acc[l]+=1
  peaks=[max(x,y)for x,y in zip(acc,peaks)]
 return max(peaks),max(acc[0]+acc[1],acc[2]+acc[3])
def tests():
 o=[legal_options(1,0,0)]*6
 s=[1,1,1,4,1,4];u=[1,1,4,1,1,4]
 a=summarize_path(s,o);b=summarize_path(u,o)
 need(all(a[k]==b[k]for k in ('pair_repeat','pair_cross_hand','pair_leap')),'same pair histograms')
 need(a['short_jack3']>b['short_jack3'] and a['hand_alt3']>b['hand_alt3'],'sequence order identifiable beyond proportions')
 x=[1,2,4,8];o4=[legal_options(1,0,0)]*4
 need(summarize_path(x,o4)['directional_stair']==summarize_path([mirror(v)for v in x],o4)['directional_stair']==2,'directional mirror relation')
 need(summarize_path([1,2,1,2],o4)['directional_stair']==0,'adjacent reversals not stairs')
 o2=legal_options(2,0,0)
 need(pair(3,6,o2)['shared_lanes']==1 and pair(3,12,o2)['shared_lanes']==0,'same widths different anchored transfer')
 opts=legal_options(3,0,0)
 need(pair(7,11,opts)['mandatory_reuse_min']==2 and pair(7,11,opts)['optional_reuse']==0,'forced reuse not optional')
 opts=legal_options(2,1,4)
 need(all(z&1==0 and z&4 and z.bit_count()==2 for z in opts),'fixed held lane and new LN mandatory across candidates')
 need(pair(2,6,opts)['shared_lanes']==1,'legal chosen anchored candidate')
 g,e=groups([0,80,160,240,700,780,860],[400]*7,[0,.2,.4,.6,1.75,1.95,2.15])
 need(g==[(0,4),(4,7)],'rest boundary')
 g,e=groups([0,80,160,240,320],[200,200,200,200,200],[3.0,3.4,3.8,4.2,4.6])
 need(g==[(0,3)],'exact bar split with short remainder retained elsewhere')
 e=fast_edges([0,20,120,270],[400,400,250,250]);need(e[0]['rare_ultrafast'] and e[0]['fast'],'rare ultrafast preserved')
 need(e[2]['fast'] is False,'tempo-relative geometry, not unconditional absolute cap')
 need(choose_pair_same_candidates([2.,1.8,1.7],[0.,1.,3.],[True,True,True],0.)==(0,0),'zero residual exactly A')
 need(choose_pair_same_candidates([2.,1.8,1.7],[0.,1.,3.],[True,True,False],.5)==(0,1),'same pool with supported relational change')
 need(choose_pair_same_candidates([2.,1.8,1.7],[0.,1.,3.],[False]*3,.5)==(0,0),'unknown context abstains')
 need(choose_pair_same_candidates([1.,1.],[0.,0.],[True,True],.5)==(0,0),'stable equal-score tie')
 t=[0,80,160,240,320,400]
 need(load(t,[1]*6)[0]>load(t,[1,4,1,4,1,4])[0] and load(t,[1]*6)[1]>load(t,[1,4,1,4,1,4])[1],'same timing and width different accumulated pressure, not score claim')
 need(triple(1,2,4)['directional_stair'] and triple(1,1,4)['directional_stair'] is False,'carry preceding two masks for cross-boundary relation')
 return {'synthetic_contracts':18,'no_actual_source_or_model':True,'relation_factors_not_exclusive_style':True,'candidate_rank_boundary_only':True}
if __name__=='__main__':print(json.dumps(tests(),indent=2))
