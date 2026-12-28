"""Experimental F inference adapter; no chart placement, no audio bytes, no held-out IO."""
from pathlib import Path
import json,numpy as np,torch
import pilot_f as f
def load_f(directory=None):
 root=f.HERE if directory is None else Path(directory).resolve()
 p=json.loads((root/'policy-frozen.json').read_text('utf-8'))
 if p.get('no_validation_used') is not True or p.get('c_threshold')!=.45:raise ValueError('Expected frozen F policy')
 models=[]
 for seed in f.SEEDS:
  a=torch.load(root/('seed-'+str(seed)+'.pt'),weights_only=True,map_location='cpu')
  if a.get('epoch')!=f.EPOCHS or a.get('seed')!=seed or a.get('Csha')!=f.e.Csum:raise ValueError('Invalid F checkpoint')
  m=f.Net(int(a['input_width']));m.load_state_dict(a['state']);models.append(m.eval())
 return models,p['chosen']
def predict_candidates(mel,n_samples,keys,loaded):
 """mel: canonical in-memory 80-band log-power spectrum, frame hop 240 at 24kHz.
 Returns only existing C candidate times, evidence scores. Caller keeps musical selection and human review.
 """
 m=np.asarray(mel,dtype=np.float32)
 if m.ndim!=2 or m.shape[-1]!=80 or not 0<int(n_samples)<=24_000*900 or not np.isfinite(m).all() or n_samples%1 or len(m)!=f.b.pcm_logmel.__globals__['frame_count'](int(n_samples),240):raise ValueError('Wrong canonical feature shape/length')
 if keys not in (4,6):raise ValueError('Only ordinary 4K or 6K')
 models,policy=loaded
 t,l,x,fl=f.features(m);keep=t<float(n_samples)/24.;t,l,x=t[keep],l[keep],x[keep]
 r,g=f.modelout(models,x,keys);score=f.policy_score(l,r,g,policy['rs'],policy['noise_cut']);ii=score>=.45
 return {'status':'research_candidate_F_not_default','time_ms':t[ii],'score':score[ii],'noise_gate_probability':g[ii],'all_proposals':len(t)}
