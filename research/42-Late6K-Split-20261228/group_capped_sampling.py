"""Manifest-only group-capped plan: no reading chart or audio contents."""
from pathlib import Path
import csv,hashlib,sys,json,collections
ROOT=Path(__file__).resolve().parent;S=202612281958
def rank(*v):return hashlib.sha256('\0'.join(map(str,v)).encode()).hexdigest()
def pick_charts(rows,epoch,key=None):
 gs=collections.defaultdict(list)
 for r in rows:
  if r['role']!='train':raise ValueError('training roles only')
  if key is None or r['keys']==str(key):gs[(r['song_group'],r['keys'])].append(r)
 for (g,k),rr in sorted(gs.items()):
  chosen=sorted(rr,key=lambda x:rank(S,epoch,g,k,x['event_sha256']))[:4]
  for r in chosen:yield dict(r,epoch=epoch,selected_within_key_chart_weight=1/len(chosen))
def cap_windows(items,epoch,g,k):
 """items: (unique_id, set of known rare tags). No duplicate target IDs. Returns <=2048 targets and <=32 targets per rare tag."""
 counts=collections.Counter();seen=set();selected=[]
 for identifier,tags in sorted(items,key=lambda x:rank(S,epoch,g,k,x[0])):
  tags=set(tags)
  if identifier in seen or any(counts[t]>=32 for t in tags):continue
  selected.append(identifier);seen.add(identifier);counts.update(tags)
  if len(selected)==2048:break
 return selected
if __name__=='__main__':
 epoch=int(sys.argv[1]) if len(sys.argv)>1 else 0
 with (ROOT/'train.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
 plan=list(pick_charts(rows,epoch))
 group=collections.Counter((r['song_group'],r['keys']) for r in plan)
 assert all(x<=4 for x in group.values())
 assert len(cap_windows([(str(i),{'test'}) for i in range(300)],epoch,'test',6))==32
 print(json.dumps({'epoch':epoch,'selected_charts':len(plan),'key_groups':len(group),'max_charts':max(group.values()),'rare_window_quota_test':32}))
