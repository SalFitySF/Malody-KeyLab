"""Run from this folder: python run.py train | validation | all. Standard library only."""
from __future__ import annotations
import argparse,ctypes,json,os,sys,time
from pathlib import Path
from corpus import ROOT,HASHES,OLD,digest,manifests,charts,load_old
from model import Model,Old
HERE=Path(__file__).resolve().parent
def store(name,obj):
 (HERE/name).write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('action',choices=['train','validation','all']);arg=ap.parse_args()
 if os.name=='nt': ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000) # BELOW_NORMAL_PRIORITY_CLASS
 rows=manifests();path=HERE/'candidate.json.gz'
 if arg.action in ('train','all'):
  model=Model();start=time.monotonic();print('TRAIN: byte-verified native 6K train subset 263 / 108; one thread',flush=True)
  for i,(r,data) in enumerate(charts(rows['train']),1):
   model.update(data)
   if i%30==0:print('train',i,'/ 263',dict(model.summary),flush=True)
  model.finish();model.save(path);count=dict(model.summary)
  out={'stage':'trained_not_deployed','split_sha256':HASHES,'model_sha256':digest(path.read_bytes()),'compressed_bytes':path.stat().st_size,'learned_nonzero_counts':{'lane':sum(len(x) for x in model.lane.c.values()),'hold':sum(len(x) for x in model.hold.c.values()),'duration':sum(len(x) for x in model.dur.c.values())},'duration_representatives_ms':model.reps,'training':count,'train_groups':108}
  store('training.json',out);print('trained',out,'seconds',round(time.monotonic()-start,1),flush=True)
 if arg.action in ('validation','all'):
  from evaluate import evaluate
  m=Model.load(path);frozen=json.loads((HERE/'training.json').read_text(encoding='utf-8'))
  if digest(path.read_bytes())!=frozen['model_sha256']:raise ValueError('changed model')
  results=evaluate(m,Old(load_old()),charts(rows['validation']))
  results.update(model_sha256=frozen['model_sha256'],old_model_sha256=OLD,input_sha256=HASHES,default_deployment=False,holdout_accessed=False)
  store('validation.json',results);print(json.dumps({'validation':results['counts'],'primary_bits':results['macro']['primary_bits'],'paired_wins':results['paired_wins']},indent=2),flush=True)
if __name__=='__main__':main()
