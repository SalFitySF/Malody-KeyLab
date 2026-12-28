"""Clarify intentionally quarantined subgroup; structural audit only, no .wav files opened or mixed."""
from pathlib import Path
from collections import Counter
import csv, json, zipfile
import prep
rows,counts=prep.readsplit(); out={}
for split in prep.SH:
 cnt=Counter(); cases=[]
 for pack,rr in prep.group([r for r in rows if r['split']==split],'pack').items():
  with zipfile.ZipFile(prep.RAW/pack) as z:
   for r in rr:
    info=z.getinfo(r['member']); b=z.read(info);prep.check(prep.sha(b)==r['chart_sha256'],'chart fingerprint changed')
    pr,m,n,cs,ev,=prep.parsechart(b)
    k='both' if ev and cs else 'events_only' if ev else 'note_sample_only' if cs else 'none'
    cnt[k]+=1
    if cs or ev:
     cases.append({'chart':r['chart_sha256'],'group':r['song_group'],'keys':r['keys'],'class':k,'heads':n,'heads_explicitly_naming_sample':cs,'storyboard_sample_events':ev})
 vals=sorted(c['heads_explicitly_naming_sample']/c['heads'] for c in cases if c['heads_explicitly_naming_sample'])
 med=(vals[(len(vals)-1)//2]+vals[len(vals)//2])/2 if vals else None
 out[split]={'class_counts':dict(cnt),'median_fraction_if_note_samples':med,'custom_note_fraction_lt_1pct':sum(v<.01 for v in vals),'custom_note_fraction_gt_75pct':sum(v>.75 for v in vals),'quarantined_refs':cases}
prep.obj(prep.HERE/'sample-coverage-audit.json',out)
for s,v in out.items():print(s,{k:x for k,x in v.items() if k!='quarantined_refs'})
