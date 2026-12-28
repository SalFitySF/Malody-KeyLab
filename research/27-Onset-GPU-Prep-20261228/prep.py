"""Local-only, CPU-only. Does not open the registry, holdout folder, or any file named by them.
python -B prep.py --groups-per-key 1  [--cache] ; --all after explicit resource coordination.
No identifiers/features/labels are transmitted. No raw audio saved.
"""

# Private receipt values are intentionally not distributed.
import sys as _keylab_sys
from pathlib import Path as _keylab_Path
_keylab_sys.path.insert(0, str(_keylab_Path(__file__).resolve().parent.parent))
from local_receipts import digest as _private_digest
import os
for _k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[_k]="1"
import argparse, collections as C,csv,hashlib,io,json,subprocess,sys,time,zipfile
from pathlib import Path,PurePosixPath
import numpy as np
import imageio_ffmpeg
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
RAW=(ROOT/'data-incoming').resolve()
SPL=ROOT/'23-Evening-Split-20261228'
SH={'train':_private_digest('27_prep_receipt_1'),'validation':_private_digest('27_prep_receipt_2')}
OLD=_private_digest('27_prep_receipt_3')
DSP={'sample_rate':24000,'hop_samples':240,'n_fft':1024,'n_mels':80}
def sha(b): return hashlib.sha256(b).hexdigest()
def obj(p,x): p.write_text(json.dumps(x,indent=2,ensure_ascii=True,allow_nan=False),'utf-8')
def check(x,msg):
 if not x: raise ValueError(msg)
def readsplit():
 rows=[]; counts={}; owners={k:{} for k in ('song_group','audio_sha256','pack_sha256','chart_sha256','event_sha256')}
 for s,h in SH.items():
  p=SPL/(s+'.csv');data=p.read_bytes();check(sha(data)==h,'wrong split digest')
  rr=list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))
  for r in rr:
   check(r['split']==s and r['mode']=='3' and r['keys'] in ('4','6') and r['specialstyle']=='0' and r['status']=='ordinary_candidate','unexpected row')
   for k in owners:
    v=r[k]; check(len(v)==64 and owners[k].setdefault(v,s)==s,k+' overlaps/corrupt')
   pp=(RAW/r['pack']).resolve(strict=True);check(pp.is_relative_to(RAW) and pp.suffix.lower()=='.osz','bad pack')
  counts[s]={k:len({r[k] for r in rr}) for k in ['song_group','audio_sha256','pack_sha256','chart_sha256']}
  counts[s]['keys']=dict(C.Counter(r['keys'] for r in rr));rows+=rr
 return rows,counts
def runtime():
 src=next(ROOT.glob('08-*/Malody-Onset-C-v3-private-pilot.zip'));check(sha(src.read_bytes())==OLD,'wrong reference bundle')
 d=HERE/'old_inference_only';d.mkdir(exist_ok=True)
 with zipfile.ZipFile(src) as z:
  for n in ('partition.py','dataset.py','selector.py','research_v2.py','local_audio.py','model_v1.json','model_B.json','model_C.json'):
   v=z.read('run/'+n);p=d/n
   if p.exists():check(p.read_bytes()==v,'old dependency changed; abort')
   else:p.write_bytes(v)
 sys.path.insert(0,str(d))
def selected(rows,n,all_):
 by=C.defaultdict(list)
 for r in rows:by[r['song_group']].append(r)
 if all_: return set(by)
 picked=set()
 for s in SH:
  for k in ('4','6'):
   eligible=sorted(g for g,rr in by.items() if rr[0]['split']==s and any(x['keys']==k for x in rr))
   picked.update(eligible[:n])
 return picked
def parsechart(b):
 sec=''; props={}; times=[]; custom=0;evs=0;tpm=0;hits=0
 for raw in b.decode('utf-8-sig').splitlines():
  l=raw.strip()
  if l.startswith('[') and l.endswith(']'):sec=l;continue
  if not l or l.startswith('//'):continue
  if sec in ('[General]','[Difficulty]','[Metadata]') and ':' in l:
   k,v=l.split(':',1);props[k.strip()]=v.strip()
  if sec=='[Events]' and l.split(',',1)[0].lower() in ('sample','5'):evs+=1
  if sec=='[HitObjects]':
   a=l.split(','); t=int(a[2]);tp=int(a[3]);check(tp&129 and not tp&~(129+4+16+32+64), 'unsupported note type')
   times.append(t);hits+=1;sample=a[5].split(':',1)[1] if tp&128 and len(a)>5 and ':' in a[5] else (a[5] if len(a)>5 else '')
   if len(sample.split(':',4))==5 and sample.split(':',4)[-1].strip():custom+=1
 return props,np.unique(np.array(times,dtype=np.int32)),hits,custom,evs
def getfiles(rr,packOK):
 crows=[];aud=None;ext=None
 for path,selection in group(rr,'pack').items():
  pp=(RAW/path).resolve(strict=True)
  if not packOK.get(path):
   with pp.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
   check(all(r['pack_sha256']==h for r in selection),'pack mismatch');packOK[path]=h
  with zipfile.ZipFile(pp) as z:
   names=C.defaultdict(list)
   for i in z.infolist():names[i.filename.replace('\\','/').casefold()].append(i)
   for r in selection:
    ii=z.getinfo(r['member']);check(ii.file_size<=24*1024**2 and not ii.flag_bits&1,'large/encrypted chart')
    b=z.read(ii);check(sha(b)==r['chart_sha256'],'chart mismatch');pr,ms,count,custom,evs=parsechart(b)
    check(int(pr['Mode'])==3 and int(float(pr['CircleSize']))==int(r['keys']) and count==int(r['heads']),'chart statistics mismatch')
    af=pr['AudioFilename'].strip('"').replace('\\','/'); rel=PurePosixPath(r['member'].replace('\\','/')).parent/af
    opts=names.get(str(rel).casefold(),[]) or names.get(af.casefold(),[])
    check(len(opts)==1,'missing/ambiguous selected audio'); i=opts[0];check(i.file_size<=128*1024**2 and not i.flag_bits&1,'oversize/encrypted audio')
    if aud is None:
     aud=z.read(i);check(sha(aud)==r['audio_sha256'],'audio mismatch');ext=PurePosixPath(i.filename).suffix.lower()
    crows.append((r,ms,custom,evs,pr.get('AudioLeadIn','0')))
 return crows,aud,ext
def group(rows,key):
 d=C.defaultdict(list)
 for r in rows:d[r[key]].append(r)
 return d
def decode(data,ext):
 fmt={'.mp3':'mp3','.ogg':'ogg','.opus':'ogg','.flac':'flac','.wav':'wav','.m4a':'mov','.aac':'aac'}[ext]
 exe=imageio_ffmpeg.get_ffmpeg_exe()
 # Force the demuxer and permit no filesystem/HTTP protocol in the demuxer. The media is never executed or saved.
 cmd=[exe,'-hide_banner','-nostdin','-v','error','-xerror','-threads','1','-max_alloc','134217728','-protocol_whitelist','pipe','-f',fmt]
 if fmt=='mov':cmd+=['-enable_drefs','0','-use_absolute_path','0']
 p=subprocess.run(cmd+['-i','pipe:0','-map','0:a:0','-vn','-sn','-dn','-ac','1','-ar','24000','-t','901','-threads','1','-c:a','pcm_s16le','-f','s16le','pipe:1'],input=data,capture_output=True,timeout=150)
 check(p.returncode==0 and 0<len(p.stdout)<=900*48000 and len(p.stdout)%2==0,'audio decode gate')
 return np.frombuffer(p.stdout,dtype='<i2')
def gather(rows,gs,cache):
 from local_audio import pcm_logmel
 from selector import feature_matrix,score,peaks,summarize
 from research_v2 import feature_context,predict
 models={n:json.loads((HERE/'old_inference_only'/('model_'+n+'.json')).read_text()) for n in ('v1','B','C')}
 packOK={};audit=[]; pools={s:[] for s in SH};fail=[]; cacheidx=[];meter=C.Counter()
 for audio,rr in sorted(group([r for r in rows if r['song_group'] in gs],'audio_sha256').items()):
  r=rr[0];check(len({(q['split'],q['song_group']) for q in rr})==1,'audio alias across groups')
  try:
   t=time.perf_counter(); cr,compressed,ext=getfiles(rr,packOK);pcm=decode(compressed,ext);dur=len(pcm)/24.;mel=pcm_logmel(pcm,DSP)
   check(mel.ndim==2 and mel.shape[1]==80 and np.isfinite(mel).all(),'frontend error')
   eligible=[];flags=C.Counter()
   for q,ms,cs,ev,lead in cr:
    # An authored head outside audible media or custom keyed samples requires separate inspection.
    reason='out_of_audio' if len(ms)==0 or ms[0]<0 or ms[-1]>=dur else ('custom_or_storyboard_samples' if cs or ev else '')
    if reason:flags[reason]+=1
    else:eligible.append((q,ms))
   refs=[np.array(a,dtype=np.int32) for a in {tuple(ms.tolist()) for _,ms in eligible}]
   x,_=feature_matrix(mel,10);xe=feature_context(mel,10,True);can={}
   for n in models:
    prob=score(x,models[n]) if n=='v1' else predict(xe,models[n]);ts,sc=peaks(prob,10.)
    keep=ts<dur;can[n]=(ts[keep],sc[keep])
   if refs:pools[r['split']].append((r['song_group'],refs,can))
   nn=sum(len(m) for m in refs);meter['decoded_s']+=dur/1000.;meter['frames']+=len(mel)
   audit.append(dict(split=r['split'],group=r['song_group'],audio_sha256=audio,codec=ext,seconds=round(dur/1000.,3),charts=len(cr),eligible_charts=len(eligible),unique_ref_paths=len(refs),quarantine=dict(flags),cpu_seconds=round(time.perf_counter()-t,3),frames=len(mel)))
   if cache and eligible:
    d=HERE/'private-cache'/r['split'];d.mkdir(parents=True,exist_ok=True);p=d/(audio+'.npz')
    # Keep references separate and retain per-chart key count, NOT a union used as every chart's truth.
    offsets=np.r_[0,np.cumsum([len(ms) for q,ms in eligible])].astype(np.int32)
    np.savez(p,mel=mel.astype(np.float16),head_ms=np.concatenate([ms for q,ms in eligible]),chart_offsets=offsets,chart_sha256=np.array([q['chart_sha256'] for q,ms in eligible]),keys=np.array([int(q['keys']) for q,ms in eligible],np.uint8),n_samples=np.int32(len(pcm)))
    cacheidx.append(dict(group=r['song_group'],split=r['split'],audio=audio,file=str(p.relative_to(HERE)),charts=len(eligible)))
  except (OSError,KeyError,ValueError,subprocess.TimeoutExpired,zipfile.BadZipFile,UnicodeError) as e:fail.append(dict(audio=audio,split=r['split'],reason=type(e).__name__+': '+str(e)[:120]))
  print('finished_audio',len(audit)+len(fail),'errors',len(fail),flush=True)
 scores={}
 for s,pool in pools.items():
  if pool:scores[s]={n:summarize(pool,n,float(m['threshold'])) for n,m in models.items()}
 return dict(audit=audit,errors=fail,verified_packs=len(packOK),baseline_default_threshold={n:m['threshold'] for n,m in models.items()},scores=scores,total=meter,cache=cacheidx)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--groups-per-key',type=int,default=1);ap.add_argument('--all',action='store_true');ap.add_argument('--cache',action='store_true')
 args=ap.parse_args();check(1<=args.groups_per_key<=4,'use 1-4 group sample or explicit --all');rows,cnt=readsplit()
 manifest=[{k:r[k] for k in ['split','song_group','keys','audio_sha256','chart_sha256','event_sha256','pack_sha256','pack','member']} for r in rows]
 with (HERE/'local_manifest.csv').open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=manifest[0]);w.writeheader();w.writerows(manifest)
 obj(HERE/'split-audit.json',dict(splits=cnt,sha256=SH,zero_overlap=['song_group','audio_sha256','pack_sha256','chart_sha256','event_sha256'],all_pack_paths_present=True))
 runtime();gs=selected(rows,args.groups_per_key,args.all); t=time.perf_counter();result=gather(rows,gs,args.cache);result.update(number_of_selected_groups=len(gs),selection='all' if args.all else 'lowest group hashes per split and key count',elapsed_s=round(time.perf_counter()-t,3),sealed_opened=False,gpu_started=False)
 obj(HERE/('all-report.json' if args.all else 'sample-report.json'),result);print('CPU-only completed',len(result['audit']),'audio(s)', 'quarantined_failures',len(result['errors']),round(result['elapsed_s'],2),'s')
 if result['errors']:sys.exit(2)
if __name__=='__main__':main()
