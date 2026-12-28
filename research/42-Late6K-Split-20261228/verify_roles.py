"""Manifest-only verification; never opens raw archive contents."""
from pathlib import Path
import hashlib,csv,json,collections
p=Path(__file__).resolve().parent
def h(x):return hashlib.sha256(x).hexdigest()
for l in (p/'SHA256SUMS.txt').read_text().splitlines():
 z,n=l.split('  ');assert h((p/n).read_bytes())==z
s=json.loads((p/'split-summary.json').read_text());i=p.parent/'38-Evening-Late-6K-Inventory-20261228';f=p.parent/'23-Evening-Split-20261228'
assert h((i/'SHA256SUMS.txt').read_bytes())==s['source_receipt_sha256'] and h((f/'SHA256SUMS.txt').read_bytes())==s['prior23_receipt_sha256']
def R(q):return list(csv.DictReader(q.open(encoding='utf-8-sig')))
source={r['event_sha256']:r for r in R(i/'candidates-unsplit.csv')};known=set();allgroups={};events=set()
sig='song_group pack_sha256 chart_sha256 audio_sha256 event_sha256 artist_title_token set_token title_token'.split()
for m in ['train.csv','validation.csv','sealed-holdout/manifest.csv']:
 for r in R(f/m):known.update(r[k] for k in sig if r.get(k))
seen={}
for role in ['train','development']:
 rr=R(p/(role+'.csv'));groups={r['song_group'] for r in rr};w=collections.defaultdict(float);w_all=collections.defaultdict(float)
 for r in rr:
  assert r['role']==role and r['event_sha256'] not in events and all(r[k]==v for k,v in source[r['event_sha256']].items());events.add(r['event_sha256'])
  assert int(r['max_charts_per_key_group_epoch'])==4 and int(r['max_target_rows_per_key_group_epoch'])==2048 and int(r['max_target_rows_per_rare_label_group_epoch'])==32
  for k in sig:
   if r[k]:assert r[k] not in known and seen.setdefault(r[k],role)==role
  allgroups[r['song_group']]=role;w[(r['song_group'],r['keys'])]+=float(r['within_key_chart_weight']);w_all[r['song_group']]+=float(r['all_keys_chart_weight'])
 assert all(abs(v-1)<1e-8 for v in w.values()) and all(abs(v-1)<1e-8 for v in w_all.values())
 assert len(groups)==s['counts'][role]['song_groups'] and len(rr)==s['counts'][role]['charts']
 print(role,len(rr),len(groups),dict(collections.Counter(r['keys'] for r in rr)))
missing=R(p/'unavailable.csv');assert len(missing)==s['unavailable_charts']==8
for r in missing:
 assert r['role']=='unavailable_missing_source' and r['song_group'] not in allgroups and r['event_sha256'] not in events and all(r[k]==v for k,v in source[r['event_sha256']].items())
 events.add(r['event_sha256'])
assert set(events)==set(source) and len(allgroups)==117
print('PASS: exact candidate partition (one missing group inactive), pinned 23 roles unchanged, no cross-role/prior identity overlap, group weights sum to 1.')
