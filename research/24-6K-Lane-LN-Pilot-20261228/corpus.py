"""Allowlisted manifest reader. Only .osu bytes, never an archive audio member."""

# Private receipt values are intentionally not distributed.
import sys as _keylab_sys
from pathlib import Path as _keylab_Path
_keylab_sys.path.insert(0, str(_keylab_Path(__file__).resolve().parent.parent))
from local_receipts import digest as _private_digest
from pathlib import Path
import bisect,csv,gzip,hashlib,io,json,math,zipfile
from collections import Counter
ROOT=Path(__file__).resolve().parent.parent
HASHES={'train':_private_digest('24_corpus_receipt_1'),'validation':_private_digest('24_corpus_receipt_2')}
EXP={'train':(263,108),'validation':(57,23)}
OLD=_private_digest('24_corpus_receipt_3')
def digest(b):return hashlib.sha256(b).hexdigest()
def manifests(root=ROOT):
 out={}
 for k,want in HASHES.items(): # No general-purpose split reader; no holdout path.
  b=(root/'23-Evening-Split-20261228'/(k+'.csv')).read_bytes()
  if digest(b)!=want:raise ValueError('frozen manifest SHA mismatch: '+k)
  allrows=csv.DictReader(io.StringIO(b.decode('utf-8-sig')))
  sel=[r for r in allrows if (r['status'],r['mode'],r['keys'],r['specialstyle'])==('ordinary_candidate','3','6','0')]
  if any(r['split']!=k or r['problem'] or r['special_hint'] for r in sel):raise ValueError('contaminated 6K subset')
  if (len(sel),len({r['song_group'] for r in sel}))!=EXP[k]:raise ValueError('unexpected chart/group count')
  if len({r['chart_sha256'] for r in sel})!=len(sel):raise ValueError('duplicate')
  out[k]=sel
 for key in ('song_group','pack_sha256','chart_sha256','audio_sha256','event_sha256'):
  a={r[key] for r in out['train'] if r[key]};b={r[key] for r in out['validation'] if r[key]}
  if a&b:raise ValueError('split overlap: '+key)
 return out
def charts(rows,root=ROOT):
 origin=(root/'data-incoming').resolve()
 for r in rows:
  path=(origin/r['pack']).resolve();m=r['member']
  if not path.is_relative_to(origin) or path.suffix.lower()!='.osz' or not m.lower().endswith('.osu'):raise ValueError('unsafe input path/type')
  with zipfile.ZipFile(path) as z:
   i=z.getinfo(m)
   if i.file_size>32*1024*1024:raise ValueError('large chart')
   b=z.read(i)
  if digest(b)!=r['chart_sha256']:raise ValueError('chart byte SHA mismatch')
  rows6=parse(b)
  vals=[n for _,_,notes in rows6 for _,n in notes]
  if len(vals)!=int(r['heads']) or sum(n>0 for n in vals)!=int(r['ln_heads']):raise ValueError('manifest event counts mismatch')
  yield r,rows6
def parse(raw):
 section='';meta={};red=[];chart={}
 for line in raw.decode('utf-8-sig','replace').splitlines():
  line=line.strip()
  if not line or line.startswith('//'):continue
  if line.startswith('['):section=line;continue
  if section in ('[General]','[Difficulty]') and ':' in line:
   k,v=line.split(':',1);meta[k.strip()]=v.strip()
  elif section=='[TimingPoints]':
   v=line.split(',');dur=float(v[1])
   if math.isfinite(dur) and dur>0 and (len(v)<7 or v[6].strip()=='1'):red.append((float(v[0]),dur))
  elif section=='[HitObjects]':
   v=line.split(',');x,t,typ=int(v[0]),int(v[2]),int(v[3]);c=min(5,x*6//512)
   if not 0<=x<=512 or (typ&129) not in (1,128):raise ValueError('not native head')
   hold=bool(typ&128);length=int(v[5].split(':',1)[0])-t if hold else 0
   if hold and length<=0:raise ValueError('nonpositive hold')
   d=chart.setdefault(t,{})
   if c in d:raise ValueError('duplicate lane/time')
   d[c]=length
 if int(meta.get('Mode','-1'))!=3 or float(meta.get('CircleSize','-1'))!=6 or int(meta.get('SpecialStyle','0'))!=0:raise ValueError('not ordinary 6K')
 if not chart:raise ValueError('empty chart')
 red.sort();p=0;anchor=0.;beat=500.;out=[];ends=[-10**12]*6
 for t,d in sorted(chart.items()):
  while p<len(red) and red[p][0]<=t:anchor,beat=red[p];p+=1
  if any(ends[c]>t for c in d):raise ValueError('source lane hold conflict')
  for c,n in d.items():ends[c]=t+n
  beatpos=((t-anchor)/beat)%1;dist=min(beatpos,1-beatpos)
  phase=0 if dist<=.075 else 1 if abs(beatpos-.5)<=.075 else 2
  out.append((t,(beat,phase),tuple(sorted(d.items()))))
 return out
def load_old(root=ROOT):
 package=next(root.glob('10-*/Malody-KeyLab-v0.3.1-local-pilot.zip'))
 with zipfile.ZipFile(package) as z:
  w=z.read('malody-chart-lab-v031/models/lanes-local-v1.json.gz')
 if digest(w)!=OLD:raise ValueError('old baseline bytes changed')
 d=json.loads(gzip.decompress(w))
 if d['schema']!='keymask-markov-v1':raise ValueError('old schema')
 counts={k:{int(c):a for c,a in v.items()} for k,v in d['counts'].items() if k=='g/6' or '/6/' in k}
 return counts