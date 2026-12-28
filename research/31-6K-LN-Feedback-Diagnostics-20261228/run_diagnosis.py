"""Train-only causal diagnosis. No validation entry point."""
import argparse,ctypes,os,time
from diagnostics import *
def save(name,out):
 p=HERE/name;p.write_text(json.dumps(out,sort_keys=True,indent=2,allow_nan=False)+'\n',encoding='utf-8');return sha(p)
def summary(x):return {'score':x['score'],'macro':{k:x['sample_macro'][k] for k in ('ln_per_head','ln500_per_head','with_active_hold_per_grid_row','mask_entropy','heads_per_grid','p95_heads_in_preceding_4s')},'counts':x['counts'],'ratio':x['ratio']}
class Raw:
 guard_rows=0
 def __init__(self,m):self.m=m
 def sample(self,s,t,bp,nxt,rng):return self.m.sample(s,t,bp,rng)
def main():
 if os.name=='nt':ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
 if (HERE/'diagnosis.json').exists():raise ValueError('do not overwrite')
 if sha(FIT)!=FIT_SHA:raise ValueError('fit weight changed')
 f,c=group_split();print('training-only fit 191/81, internal diagnostic 72/27',flush=True)
 full=Model.load(FIT);reduced=refit_no_ratio(full,f)
 p=HERE/'no_recent_ln_ratio_fit.json.gz';reduced.save(p);d=list(charts(c))
 print('matched refit complete',dict(reduced.summary),sha(p),flush=True)
 end=teacher(d,[('original',full,None),('fixed_ratio',full,2),('refit_no_ratio',reduced,2)])
 print('teacher',json.dumps(end['macro']),flush=True)
 ref=rc_profile(d);comparisons={}
 # Raw reproduces previous conditional decoding. The factorized basis uses
 # same per-head categorical RNG for both arms of the 2x2 design.
 specs=[('raw_original',Raw(full),False),('factor_original',Decoder(full),True),('fixed_ratio',Decoder(full,2),False),
        ('refit_no_ratio',Decoder(reduced,2),False),('original_next_clock',Decoder(full,guard=True),False),
        ('refit_no_ratio_next_clock',Decoder(reduced,2,guard=True),False)]
 for n,dec,diag in specs:
  out=roll(d,dec,ref,feedback=diag);comparisons[n]=out;print(n,json.dumps(summary(out)),flush=True)
 ref_macro=comparisons['raw_original']['ref_macro']
 result={'source_train_sha256':HASHES['train'],'prior_fit_weight_sha256':FIT_SHA,'ablation_fit_weight_sha256':sha(p),'fit':{'groups':81,'charts':len(f),'counts':dict(reduced.summary)},'internal':{'groups':27,'charts':len(c)},
  'train_only':True,'validation_read':False,'holdout_read':False,'teacher':end,'reference_macro':ref_macro,'reference_per_group':{k:v.report() for k,v in ref.items()},'rollout':comparisons,
  'disclaimer':'Calibration cohort used previously, not independent; real reference onset grid only. No model deployment.'}
 print('diagnosis written',save('diagnosis.json',result),flush=True)
if __name__=='__main__':main()
