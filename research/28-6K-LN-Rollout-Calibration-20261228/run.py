"""Fit and policy selection solely on frozen training groups. Then one validation comparison."""
import argparse,csv,ctypes,io,itertools,json,os,time
from calibration import *
from corpus import EXP,manifests
def save(name,o):p=HOME/name;p.write_text(json.dumps(o,sort_keys=True,indent=2,allow_nan=False)+'\n',encoding='utf-8');return sha(p)
def read(name):return json.loads((HOME/name).read_text(encoding='utf-8'))
def training_manifest():
 p=ROOT/'23-Evening-Split-20261228'/'train.csv';raw=p.read_bytes()
 if digest(raw)!=HASHES['train']:raise ValueError('train SHA changed')
 rows=[r for r in csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))) if (r['status'],r['mode'],r['keys'],r['specialstyle'])==('ordinary_candidate','3','6','0')]
 if any(r['problem'] or r['special_hint'] or r['split']!='train' for r in rows):raise ValueError('contamination')
 groups={r['song_group'] for r in rows}
 if (len(rows),len(groups))!=EXP['train']:raise ValueError('train inventory')
 chosen=set(sorted(groups,key=lambda g:hashlib.sha256(('ln-rollout-20261228-v1:'+g).encode()).hexdigest())[:27])
 fit=[r for r in rows if r['song_group'] not in chosen];cal=[r for r in rows if r['song_group'] in chosen]
 for k in ('pack_sha256','chart_sha256','audio_sha256','event_sha256'):
  if {r[k] for r in fit if r[k]}&{r[k] for r in cal if r[k]}:raise ValueError('identity crossover '+k)
 return fit,cal
def metrics_summary(x):
 return {k:x[k] for k in ('score','gate','ratio','counts','errors') if k in x}
def calibration():
 if (HOME/'policy.json').exists() or (HOME/'validation.json').exists():raise ValueError('existing lock or validation; do not overwrite')
 start=time.monotonic();fit,cal=training_manifest();print(f'Fit-only {len(fit)} maps/81 groups, calibration {len(cal)} maps/27 groups',flush=True)
 m=Model()
 for r,a in charts(fit):m.update(a)
 m.finish();p=HOME/'fit_weights.json.gz';m.save(p)
 d=list(charts(cal));ref=refs(d)
 print('fit counts',dict(m.summary),'calibration groups',len(ref),flush=True)
 trials=[];base=rollout(d,m,ref)
 for pars in itertools.product((.4,.6,.8,1.),(1.,1.5,2.),(0.,.25)):
  q=Policy(m,*pars);report=rollout(d,q,ref);trials.append({'params':list(pars),**metrics_summary(report)})
  print('cal',pars,round(report['score'],4),report['gate'],{k:round(v,4) for k,v in report['ratio'].items()},flush=True)
 tr={'train_sha256':HASHES['train'],'fit_groups':81,'fit_charts':len(fit),'cal_groups':27,'cal_charts':len(cal),'fit_counts':dict(m.summary),
     'fit_weights_sha256':sha(p),'fit_group_sha256':digest('\n'.join(sorted({r['song_group'] for r in fit})).encode()),
     'cal_group_sha256':digest('\n'.join(sorted({r['song_group'] for r in cal})).encode()),
     'reference_model_rollout':base,'trials':trials}
 th=save('calibration.json',tr)
 admissible=sorted((r for r in trials if r['gate']),key=lambda r:(r['score'],r['params']))
 if not admissible:raise ValueError('no gate-admissible policy; calibration report kept; validation unopened')
 selected=admissible[0]
 lock={'params':selected['params'],'selection':selected,'calibration_sha256':th,'prereg_sha256':sha(HOME/'PREREG.md'),
       'fit_weights_sha256':sha(p),'candidate_full_weights_sha256':FULL_SHA,'validation_opened_during_policy_selection':False,'default_deployed':False}
 lh=save('policy.json',lock)
 print('LOCKED',selected,lh,'seconds',round(time.monotonic()-start,2),flush=True)
def validation():
 p=HOME/'validation.json'
 if p.exists():raise ValueError('validation exists: refusing repeated evaluation')
 lock=read('policy.json')
 if lock['validation_opened_during_policy_selection'] or sha(HOME/'calibration.json')!=lock['calibration_sha256'] or sha(HOME/'PREREG.md')!=lock['prereg_sha256'] or sha(HOME/'fit_weights.json.gz')!=lock['fit_weights_sha256']:
  raise ValueError('policy evidence changed')
 fp=BASE/'candidate.json.gz'
 if sha(fp)!=FULL_SHA or lock['candidate_full_weights_sha256']!=FULL_SHA:raise ValueError('full weights changed')
 m=Model.load(fp);q=Policy(m,*lock['params'])
 if m.summary['charts']!=263:raise ValueError('unexpected full weight')
 # This is the first access to validation after policy lock; manifests() reads only train and validation.
 rows=manifests()['validation'];d=list(charts(rows));r=refs(d)
 print('Policy frozen. Validating once, validation groups',len(r),flush=True)
 old=rollout(d,m,r);new=rollout(d,q,r);te=teacher(d,m,q)
 a,b=new['sample_macro'],old['sample_macro'];ref=old['ref_macro']
 # Global means plus group average shape/ratio discrepancy.
 gl=lambda x,k:abs(x[k]-ref[k])
 criteria={'reserve_no_skips_or_collisions_and_ln_ratios':new['gate'],
 'objective_lower':new['score']<old['score'],'global_ln_ratio_improved':gl(a,'ln_per_head')<gl(b,'ln_per_head'),
 'global_long_ln_ratio_improved':gl(a,'ln500_per_head')<gl(b,'ln500_per_head')}
 for k in ('width','throughput','entropy'):criteria[k+'_no_worse_than_003']=new['errors'][k]<=old['errors'][k]+.03
 grouped_diffs={g:score(v)-score(old['per_group_errors'][g]) for g,v in new['per_group_errors'].items()}
 out={'lock_sha256':sha(HOME/'policy.json'),'candidate_full_weights_sha256':FULL_SHA,'fit_policy_group_evaluation':lock['selection'],
      'validation_sha256':HASHES['validation'],'previous':old,'calibrated':new,'teacher_forced':te,'group_objective_differences':grouped_diffs,
      'passed_criteria':criteria,'all_criteria_passed':all(criteria.values()),'groups_improved':sum(v<0 for v in grouped_diffs.values()),
      'holdout_opened':False,'default_deployed':False}
 save('validation.json',out)
 print(json.dumps({'criteria':criteria,'previous':metrics_summary(old),'calibrated':metrics_summary(new),'teacher_forced':te,'groups_improved':out['groups_improved']},indent=2),flush=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=('calibrate','validate'));stage=p.parse_args().stage
 if os.name=='nt':ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
 (calibration if stage=='calibrate' else validation)()
if __name__=='__main__':main()
