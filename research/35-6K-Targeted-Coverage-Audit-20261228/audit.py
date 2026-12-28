"""Train-fit-only user-provided chart coverage audit; no music, no other split."""

# Private receipt values are intentionally not distributed.
import sys as _keylab_sys
from pathlib import Path as _keylab_Path
_keylab_sys.path.insert(0, str(_keylab_Path(__file__).resolve().parent.parent))
from local_receipts import digest as _private_digest
import sys,os,ctypes,math,bisect,json,csv,io,hashlib
from pathlib import Path
from collections import Counter,defaultdict
HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'24-6K-Lane-LN-Pilot-20261228'
assert hashlib.sha256((BASE/'corpus.py').read_bytes()).hexdigest()==_private_digest('35_audit_receipt_1')
sys.path.insert(0,str(BASE))
from corpus import charts,ROOT,digest,HASHES
def fit_only():
 # Only frozen training CSV metadata is used to exclude the other groups.
 raw=(ROOT/'23-Evening-Split-20261228'/'train.csv').read_bytes()
 if digest(raw)!=HASHES['train']:raise ValueError('train changed')
 rows=[r for r in csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))) if (r['status'],r['mode'],r['keys'],r['specialstyle'])==('ordinary_candidate','3','6','0')]
 gs={r['song_group'] for r in rows}
 if (len(rows),len(gs))!=(263,108):raise ValueError('bad manifest count')
 excluded=set(sorted(gs,key=lambda g:hashlib.sha256(('ln-rollout-20261228-v1:'+g).encode()).hexdigest())[:27])
 fit=[r for r in rows if r['song_group'] not in excluded]
 if len(fit)!=191 or len({r['song_group'] for r in fit})!=81:raise ValueError('fit split changed')
 if any(r['split']!='train' or r['special_hint'] or r['problem'] for r in fit):raise ValueError('bad fit rows')
 return fit
def band(x,limits):
 return bisect.bisect_left(limits,x)
CAT=['full_after','full_reentry','full_formed_gradual','full_same_row_six_new_ln','six_new_heads','full_min_remaining_100_200ms','full_has_next','full_release_head_within50ms','full_release_head_exact','full_next_head_gap_gt50ms','ln_duration100_200','ln_duration100_200_rehead50','tail_rehead50','tail_rehead_exact','release_adjacent_pair','release_adjacent_pair_all_rehead50','release_stair_triplet','release_stair_triplet_all_rehead50','release_distinct_triplet','release_distinct_triplet_all_rehead50','high_ln_soft_rice','high_ln_soft_single','high_ln_soft_triple','high_ln_soft_active2','high_ln_soft_active2_single','high_ln_soft_active2_triple','high_ln_strict_rice','high_ln_strict_single','high_ln_strict_triple','high_ln_strict_active2','high_ln_strict_active2_single','high_ln_strict_active2_triple','chart_multi_bpm','chart_multi_bpm_band','windows','tempo_cross_windows','mixed_windows','mixed_and_tempo_cross_windows']
def process(rows):
 z=Counter();mats=defaultdict(Counter);parts=[];heads_per_lane=[[] for _ in range(6)];releases=defaultdict(list)
 for t,bp,notes in rows:
  for c,n in notes:
   heads_per_lane[c].append(t)
   if n:releases[t+n].append((c,t,n))
 def rehead(rt,c):
  a=heads_per_lane[c];j=bisect.bisect_left(a,rt)
  return a[j]-rt if j<len(a) else math.inf
 for t,items in releases.items():
  for c,h,n in items:
   delta=rehead(t,c);z['ln_heads']+=1;z['tail_rehead50']+=int(delta<=50);z['tail_rehead_exact']+=int(delta==0)
   if 100<=n<=200:
    z['ln_duration100_200']+=1;z['ln_duration100_200_rehead50']+=int(delta<=50)
 # Do not chain across coincident release groups.
 rr=sorted(releases.items())
 for i in range(len(rr)):
  def single(i):
   t,notes=rr[i];return (t,notes[0][0]) if len(notes)==1 else None
  a=single(i)
  if a is None or i<1:continue
  b=single(i-1)
  if b is None:continue
  gap=a[0]-b[0];step=a[1]-b[1]
  if 100<=gap<=200 and abs(step)==1:
   z['release_adjacent_pair']+=1;z['release_adjacent_pair_all_rehead50']+=int(all(rehead(t,c)<=50 for t,c in (a,b)))
  if i<2:continue
  c=single(i-2)
  if c is None or not (100<=gap<=200 and 100<=b[0]-c[0]<=200):continue
  complete=all(rehead(t,l)<=50 for t,l in (a,b,c))
  if len({a[1],b[1],c[1]})==3:
   z['release_distinct_triplet']+=1;z['release_distinct_triplet_all_rehead50']+=complete
   if step==b[1]-c[1] and abs(step)==1:
    z['release_stair_triplet']+=1;z['release_stair_triplet_all_rehead50']+=complete
 hn=[len(ns) for _,_,ns in rows];ln=[sum(n>0 for c,n in ns) for _,_,ns in rows]
 ends=[-10**12]*6;last_full=False
 z['rows']=len(rows);z['heads']=sum(hn)
 for i,(t,bp,ns) in enumerate(rows):
  active=sum(e>t for e in ends);started=ln[i]
  if active+started==6:
   z['full_after']+=1
   z['full_reentry']+=int(last_full)
   z['full_formed_gradual']+=int(started<6)
   z['full_same_row_six_new_ln']+=int(started==6)
   for c,n in ns:
    if n:ends[c]=t+n
   first=min(ends)
   if first<=t:raise ValueError('invalid full state')
   if 100<=first-t<=200:z['full_min_remaining_100_200ms']+=1
   if i+1<len(rows):
    z['full_has_next']+=1;nt,bp2,nxt=rows[i+1]
    if nt<first:raise ValueError('impossible next row')
    gap=nt-first
    # Earliest-ending exact lane, not merely any later release lane.
    hit=any(ends[c]==first for c,n in nxt)
    z['full_release_head_within50ms']+=int(hit and gap<=50)
    z['full_release_head_exact']+=int(hit and gap==0)
    z['full_next_head_gap_gt50ms']+=int(gap>50)
   last_full=True
  else:
   for c,n in ns:ends[c]=t+n
   last_full=False
  z['six_new_heads']+=int(hn[i]==6)
  if i>=12 and ln[i]==0 and 2*sum(ln[i-12:i])>=sum(hn[i-12:i]):
   z['high_ln_soft_rice']+=1
   if hn[i]==1:z['high_ln_soft_single']+=1
   if hn[i]==3:z['high_ln_soft_triple']+=1
   if active>=2:
    z['high_ln_soft_active2']+=1
    if hn[i]==1:z['high_ln_soft_active2_single']+=1
    if hn[i]==3:z['high_ln_soft_active2_triple']+=1
   if ln[i-1]>0 and i+3<len(rows) and not any(ln[i:i+4]) and rows[i+3][0]-t<=1000:
    z['high_ln_strict_rice']+=1
    if hn[i]==1:z['high_ln_strict_single']+=1
    if hn[i]==3:z['high_ln_strict_triple']+=1
    if active>=2:
     z['high_ln_strict_active2']+=1
     if hn[i]==1:z['high_ln_strict_active2_single']+=1
     if hn[i]==3:z['high_ln_strict_active2_triple']+=1
  bpm=round(60000/bp[0],3);parts.append((t,bpm,ns))
 z['chart_multi_bpm']=int(len({x[1] for x in parts})>1)
 z['chart_multi_bpm_band']=int(len({band(x[1],(120,160,200)) for x in parts})>1)
 start=rows[0][0];end=rows[-1][0]
 win=defaultdict(list)
 for row in parts:
  j=(row[0]-start)//4000
  if start+(j+1)*4000<=end:win[j].append(row)
 for rs in win.values():
  heads=[n for _,_,ns in rs for c,n in ns];nr=len(heads)
  kb=band(rs[0][1],(120,160,200));kd=band(nr/4.,(6,10,14))
  q=mats[f'B{kb}D{kd}'];q['windows']+=1
  short=any(0<n<250 for n in heads);long=any(n>=500 for n in heads);tap=0 in heads;mix=short and long and tap
  tempo=len({b for t,b,ns in rs})>1
  q['short']+=short;q['long']+=long;q['mixed']+=mix;q['tempo_cross']+=tempo;q['mixed_tempo_cross']+=mix and tempo;q['heads']+=nr
  z['windows']+=1;z['mixed_windows']+=mix;z['tempo_cross_windows']+=tempo;z['mixed_and_tempo_cross_windows']+=mix and tempo
 return z,dict(mats)
def summarize(ps):
 events={};labels=['rows','heads','ln_heads']+CAT
 for k in labels:
  positive=[p for p in ps if p['counts'].get(k,0)>0];counts=Counter()
  for p in positive:counts[p['song_group']]+=p['counts'][k]
  values=sorted(counts.values(),reverse=True);total=sum(values)
  events[k]={'events':total,'charts':len(positive),'song_groups':len(values),'eligible_group_fraction':len(values)/81,
             'top_song_group_fraction_of_events':values[0]/total if total else None,
             'top5_song_groups_fraction_of_events':sum(values[:5])/total if total else None}
 cells={}
 for b in range(4):
  for d in range(4):
   name=f'B{b}D{d}';out={}
   for k in ('windows','short','long','mixed','tempo_cross','mixed_tempo_cross'):
    pos=[p for p in ps if p['cells'].get(name,{}).get(k,0)>0];c=Counter()
    for p in pos:c[p['song_group']]+=p['cells'][name][k]
    out[k]={'windows':sum(c.values()),'charts':len(pos),'song_groups':len(c)}
   cells[name]=out
 return events,cells
def main():
 if os.name=='nt':ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
 out=HERE/'coverage.json'
 if out.exists():raise ValueError('do not overwrite')
 fit=fit_only();ps=[]
 print('Only 81 fit groups / 191 ordinary six-key charts',flush=True)
 for i,(r,rows) in enumerate(charts(fit),1):
  c,m=process(rows);ps.append({'chart_sha256':r['chart_sha256'],'song_group':r['song_group'],'counts':dict(c),'cells':m})
  if i%50==0:print(i,flush=True)
 summary,cells=summarize(ps);groups=defaultdict(lambda:{'charts':0,'counts':Counter(),'cells':defaultdict(Counter)})
 for p in ps:
  q=groups[p['song_group']];q['charts']+=1;q['counts'].update(p['counts'])
  for k,v in p['cells'].items():q['cells'][k].update(v)
 data={'fit_manifest_sha256':HASHES['train'],'fit_chart_count':len(ps),'fit_group_count':len(groups),
       'fit_group_sha256':digest('\n'.join(sorted(groups)).encode()),
       'audit_scope':'fit groups only; no excluded chart member/audio/validation/holdout read','events':summary,'bpm_density_cells':cells,
       'per_chart':ps,'per_group':groups}
 out.write_text(json.dumps(data,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n',encoding='utf-8');print(json.dumps(summary,ensure_ascii=False),flush=True);print(digest(out.read_bytes()),flush=True)
if __name__=='__main__':main()
