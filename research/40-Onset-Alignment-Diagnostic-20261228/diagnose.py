"""Pure CPU diagnosis of frozen candidate timing; generated isolated diagnostic pulses only."""
import os
for _k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[_k]='1'
from pathlib import Path
import sys,json,collections as C,hashlib,time
import numpy as np,torch
from scipy.special import logit,expit
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;FP=ROOT/'30-Onset-F-Pilot-20261228';EP=ROOT/'29-Onset-E-Pilot-20261228';DP=ROOT/'27-Onset-GPU-Prep-20261228'
sys.path[:0]=[str(FP),str(EP),str(DP)]
import pilot_f as f,pilot_e as e,gpu_onset as b, runtime_f
from local_audio import pcm_logmel
from research_v2 import feature_context,predict
from selector import peaks
from dataset import frame_count
torch.set_num_threads(1)
SR=24000;H=240;L=1024;DSP=f.prep.DSP
TH={'C4':.45,'C6':.45,'E4':.50,'E6':.50,'F4':.45,'F6':.45}
Cm=e.Cmodel
Fnet,Fpol=runtime_f.load_f(FP)
Ecp=torch.load(EP/'onset-E.last.pt',weights_only=True,map_location='cpu'); assert Ecp['C_sha256']==e.Csum
Enet=e.Net(Ecp['input_width']);Enet.load_state_dict(Ecp['state']);Enet.eval()
def save(n,x):(HERE/n).write_text(json.dumps(x,allow_nan=False,ensure_ascii=True,indent=2),'utf-8')
def v(vv):return float(vv) if np.isfinite(vv) else None
def pulse(total,start,width,amp,kind='hann',seed=413):
 n=int(round(total*24));z=np.zeros(n,'<i2');i=int(round(start*24));ln=max(1,int(round(width*24)))
 w=np.hanning(ln+2)[1:-1]
 if kind=='old_hann':w=np.hanning(ln)
 if kind=='bipolar':
  rs=np.random.default_rng(seed);w=w*rs.uniform(.25,1,ln)*rs.choice([-1.,1.],ln)
  w/=max(.01,np.max(np.abs(w)))
 w=np.rint(np.clip(w*amp,-.99,.99)*32767).astype('<i2')
 a=max(0,i);q=min(n,i+ln)
 if a<q:z[a:q]=w[a-i:q-i]
 nz=np.flatnonzero(z)
 if not len(nz):raise ValueError('no pulse after clipping')
 energy=z[nz].astype(float)**2;centroid=float(np.dot(nz,energy)/energy.sum())/24
 return z,dict(nominal_ms=i/24,first_nonzero_ms=int(nz[0])/24,last_nonzero_ms=int(nz[-1])/24,energy_centroid_ms=centroid,peak_sample_ms=int(nz[np.argmax(abs(z[nz].astype(float)))])/24,clipped=not 0<=i<=i+ln<=n)
def direct_frame(pcm,frame):
 # Independent per-frame reconstruction using exact declared sample positions; no rolling block allocation.
 c=frame*H;ix=np.arange(c-L//2,c+L//2);ok=(ix>=0)&(ix<len(pcm));z=np.zeros(L,np.float64);z[ok]=pcm[ix[ok]].astype(np.float64)/32768
 win=.5-.5*np.cos(2*np.pi*np.arange(L)/L);wave=z*win;ps=np.abs(np.fft.rfft(wave))**2/(win@win)
 # Independently project across the 80 standard MEL intervals.
 def hz(m): return 700*np.expm1(m*np.log(10)/2595)
 mv=np.linspace(0,2595*np.log10(1+SR/1400),82);f=hz(mv);freq=np.arange(L//2+1)*SR/L
 vals=[]
 for a,b,c in zip(f,f[1:],f[2:]):
  weights=np.maximum(0,np.minimum((freq-a)/(b-a),(c-freq)/(c-b)));vals.append(np.log(max(1e-10,np.dot(ps,weights)/weights.sum())))
 return np.array(vals),float(wave@wave)
def infer(m,ns):
 X=feature_context(m,10.,True);p=predict(X,Cm);ts,s=peaks(p,10.);keep=ts<ns/24;ts,s=ts[keep],s[keep];out={'C4':(ts,s),'C6':(ts,s)}
 te,le,xe,fl=e.features(m);tf,lf,xf,fl2=f.features(m);assert np.array_equal(te,tf)
 keep=te<ns/24;te,le,xe,tf,lf,xf=te[keep],le[keep],xe[keep],tf[keep],lf[keep],xf[keep]
 assert np.array_equal(te,ts[s>=.03])
 with torch.inference_mode():
  for key in (4,6):
   z=Enet(torch.as_tensor(xe),torch.full((len(xe),),key-5,dtype=torch.float32),torch.as_tensor(le))[0].sigmoid().numpy() if len(xe) else np.array([])
   r,g=f.modelout(Fnet,xf,key);fs=f.policy_score(lf,r,g,Fpol['rs'],Fpol['noise_cut'])
   out['E'+str(key)]=(te,z);out['F'+str(key)]=(tf,fs)
 return p,X,out
def best(v,at,half=100):
 t=np.arange(len(v))*10.;idx=np.flatnonzero(abs(t-at)<=half)
 if not len(idx):return None
 k=int(idx[np.argmax(v[idx])]);return [k*10.,float(v[k])]
def candidate_res(t,p,anchor,th):
 ix=np.flatnonzero(abs(t-anchor)<=100)
 if len(ix):
  k=int(ix[np.argmax(p[ix])]);raw=[float(t[k]),float(p[k]),float(logit(np.clip(p[k],1e-7,1-1e-7)))]
 else:raw=None
 ii=ix[p[ix]>=th]
 if len(ii):
  j=min(ii,key=lambda k:(abs(t[k]-anchor),-p[k]));match=[float(t[j]),float(p[j])]
 else: match=None
 return dict(candidate_max=raw,match=match,total_above=int((p>=th).sum()),above_within100=int(len(ii)))
FUTURE_UP=np.r_[24:40,96:112]
FUTURE_ALL=np.r_[24:40,56:64,72:80,96:112,128:136,144:152]
def frame_score_logit(p):return float(logit(np.clip(p,1e-7,1-1e-7)))
def ablates(X,p,anchor):
 z=np.zeros(len(X)*H,'<i2') # Zero PCM yields exactly constant silence features; no source audio used.
 sil=feature_context(pcm_logmel(z,DSP),10.,True)
 idx=int(best(p,anchor)[0]/10)
 out={}
 for name,js in [('future_up',FUTURE_UP),('all_explicit_future',FUTURE_ALL)]:
  a=X.copy();a[:,js]=sil[:len(a),js];pa=predict(a,Cm);best2=best(pa,anchor)
  out[name]=dict(new_raw_max=[best2[0],best2[1]],original_peak_prob=float(p[idx]),ablated_prob_at_original_peak=float(pa[idx]),original_logit=frame_score_logit(p[idx]),ablated_logit=frame_score_logit(pa[idx]))
 return out
def one(total,ms,width,amp,kind,boundary=False,ablation=True):
 x,anchor=pulse(total,ms,width,amp,kind);a=anchor['nominal_ms'];m32=pcm_logmel(x,DSP);m=m32.astype('float16');p,X,out=infer(m,len(x));p32=predict(feature_context(m32,10.,True),Cm)
 en=np.exp(np.clip(m32.astype('float64'),-35,25)).sum(1);step=np.maximum(0,np.diff(m32,axis=0,prepend=np.broadcast_to(np.log(1e-10),m32[:1].shape))).mean(1)
 # Label independently verified against physical sample support in the exact centered windows.
 frames=range(max(0,int(a//10)-5),min(len(m),int(a//10)+7))
 err=0;support=[]
 for i in frames:
  mm,ee=direct_frame(x,i);err=max(err,float(np.max(abs(mm-m32[i]))))
  if ee>0:support.append(i*10.)
 rawbest=best(p,a);record=dict(total_ms=len(x)/24,samples=len(x),frames=len(m),strict_inside_frame_count=(len(x)-1)//H+1,canonical_frame_count=(2*len(x)+H)//(2*H)+1,frame_last_ms=(len(m)-1)*10.,nominal_width_ms=width,amplitude=amp,kind=kind,boundary=boundary,anchors=anchor,mel_linear_peak=best(en,a),mel_positive_logflux_peak=best(step,a),window_touch_times_ms=support,independent_max_abs_logmel_error=err,C_frame_max=rawbest,C_frame_max_logit=frame_score_logit(rawbest[1]),C_float32_frame_max=best(p32,a),raw_C_padding_candidates=int(((peaks(p,10.)[0]>=len(x)/24)&(peaks(p,10.)[1]>=.45)).sum()),results={})
 for name,(t,sc) in out.items():
  rr=record['results'][name]=candidate_res(t,sc,a,TH[name])
  if rr['match'] is None:rr['synthetic_energy_peak_refinement_ms']=None
  else:
   mt=rr['match'][0];ii=np.flatnonzero((np.arange(len(en))*10>=mt-10)&(np.arange(len(en))*10<=mt+60))
   rr['synthetic_energy_peak_refinement_ms']=float(ii[np.argmax(en[ii])]*10.) if len(ii) else None
 if ablation:record['ablation']=ablates(X,p,a)
 return record
def summarize(recs,name):
 times=np.array([r['anchors']['nominal_ms'] for r in recs]);before=[];after=[];raw=[];cent=[];cent_after=[];constant_shift=[];outside=0
 for r in recs:
  a=r['anchors'];q=r['results'][name]
  if q['candidate_max']:raw.append(q['candidate_max'][0]-a['nominal_ms'])
  if q['match']:
   before.append(q['match'][0]-a['nominal_ms']);cent.append(q['match'][0]-a['energy_centroid_ms'])
   if q['match'][0]+30<r['total_ms']:constant_shift.append(q['match'][0]+30-a['nominal_ms'])
  if q['synthetic_energy_peak_refinement_ms'] is not None:
   after.append(q['synthetic_energy_peak_refinement_ms']-a['nominal_ms']);cent_after.append(q['synthetic_energy_peak_refinement_ms']-a['energy_centroid_ms'])
  outside+=q['total_above']-q['above_within100']
 def metrics(vals):
  z=np.array(vals);return dict(n=len(z),misses=len(recs)-len(z),median=float(np.median(z)) if len(z) else None,mae=float(np.mean(abs(z))) if len(z) else None,within20=int((abs(z)<=20+1e-8).sum()),within30=int((abs(z)<=30+1e-8).sum()),within60=int((abs(z)<=60+1e-8).sum()))
 return dict(ncases=len(recs),raw_best_candidate=metrics(raw),accepted_offset_from_start=metrics(before),accepted_offset_from_centroid=metrics(cent),synthetic_fixed_plus30_vs_start=metrics(constant_shift),synthetic_energy_refinement_vs_start=metrics(after),synthetic_energy_refinement_vs_centroid=metrics(cent_after),detections_outside100ms=outside)
def shiftcheck():
 out=[]
 for kind in ('old_hann','bipolar'):
  for phase in (0.,3.75,7.5):
   a,_=pulse(2400,700+phase,3.,.58,kind);b0,_=pulse(2400,1300+phase,3.,.58,kind);aa=pcm_logmel(a,DSP).astype('float16');bb=pcm_logmel(b0,DSP).astype('float16');pa=predict(feature_context(aa,10.,True),Cm);pb=predict(feature_context(bb,10.,True),Cm)
   ar=pa[50:91];br=pb[110:151];out.append(dict(kind=kind,phase_ms=phase,max_abs_mel_delta=float(np.max(abs(aa[66:75].astype('f')-bb[126:135].astype('f')))),max_abs_probability_delta=float(np.max(abs(ar-br))),score_max_shift_ms=best(pb,1300+phase)[0]-best(pa,700+phase)[0]))
 return out
def reference_train():
 t=np.array([700,1430,2010,2630,3340,4150,4700,5380,6040,6830,7530,8170]);z=np.zeros(216000,'<i2')
 for ms in t:z[ms*24:ms*24+72]=np.rint(19000*np.hanning(72)).astype('<i2')
 p,X,outs=infer(pcm_logmel(z,DSP).astype('float16'),len(z));result={}
 for name,(ts,ss) in outs.items():
  pred=ts[ss>=TH[name]];i,j=b.matching(pred,t,60)
  rr=dict(count=len(pred),matched20=len(b.matching(pred,t,20)[1]),matched30=len(b.matching(pred,t,30)[1]),matched60=len(j),offsets_ms=(pred[i]-t[j]).tolist())
  result[name]=rr
 return result
def pair_challenge():
 # Synthetic controls only: a small candidate-local energy argmax may collapse multiple neighboring attacks.
 result=[]
 for gap in (20,30,40,60,80,100):
  for amps in ((.14,.6),(.60,.14),(.42,.42)):
   a,_=pulse(2400,700,3.,amps[0],'old_hann');c,_=pulse(2400,700+gap,3.,amps[1],'old_hann');z=(a.astype('int32')+c.astype('int32')).clip(-32768,32767).astype('<i2');m=pcm_logmel(z,DSP).astype('float16');p,X,outs=infer(m,len(z));ts,ss=outs['F4'];pred=ts[ss>=.45];ref=np.array([700,700+gap]);en=np.exp(m.astype('float64')).sum(1)
   near=pred[(pred>590)&(pred<700+gap+110)];re=[]
   for t in near:
    ix=np.flatnonzero((np.arange(len(en))*10>=t-10)&(np.arange(len(en))*10<=t+60))
    if len(ix):re.append(float(ix[np.argmax(en[ix])]*10))
   re=np.array(re);ru=np.unique(re);result.append(dict(gap_ms=gap,amplitudes=amps,predictions=len(near),refinement_count_before_merge=len(re),refinement_count_after_merge=len(ru),matched20_raw=len(b.matching(near,ref,20)[1]),matched30_raw=len(b.matching(near,ref,30)[1]),matched20_refined=len(b.matching(ru,ref,20)[1]),matched30_refined=len(b.matching(ru,ref,30)[1]),duplicated_refined=len(re)-len(ru)))
 return result
def dists(a):
 q=np.asarray(a,dtype=float);return dict(median=float(np.median(q)),min=float(q.min()),max=float(q.max()),mean_abs=float(np.mean(abs(q))))
def main():
 start=__import__('time').perf_counter();records=[]
 for kind in ('old_hann','bipolar'):
  for at in (690,693.75,697.5,700,703.75,707.5,1300,1303.75):
   for width in (1.,3.,6.,12.):
    for amp in (.12,.58):
     records.append(one(2400,at,width,amp,kind))
 print('interior cases completed',len(records),flush=True)
 for total in (2400,2403.125,2407.5):
  for ms in (0.,2.5,8.75,20.,55.,total-55,total-20,total-8.75,total-2.5):
   records.append(one(total,ms,3.,.58,'old_hann',True,False))
 interior=[r for r in records if not r['boundary']];edge=[r for r in records if r['boundary']];reference=[r for r in interior if r['kind']=='old_hann' and r['nominal_width_ms']==3. and r['amplitude']==.58]
 sub={'all_interior':interior,'original_3ms_amplitude_family':reference,'bipolar':[r for r in interior if r['kind']=='bipolar'],'boundaries':edge}
 diagnostics={}
 for label,rr in sub.items():
  deltas={};a=[r for r in rr if 'ablation' in r]
  for v0 in ('future_up','all_explicit_future'):
   if a:
    deltas[v0]=dict(peak_shift_from_original=dists([r['ablation'][v0]['new_raw_max'][0]-r['C_frame_max'][0] for r in a]),logit_drop_at_C_peak=dists([r['ablation'][v0]['original_logit']-r['ablation'][v0]['ablated_logit'] for r in a]))
  diagnostics[label]=dict(stft_error_max=max(r['independent_max_abs_logmel_error'] for r in rr),canonical_frame_count_errors=sum(r['canonical_frame_count']!=r['frames'] for r in rr),strict_inside_count_difference=sum(r['strict_inside_frame_count']!=r['frames'] for r in rr),raw_C_thresholded_padding_candidates=sum(r['raw_C_padding_candidates'] for r in rr),last_center_beyond_audio=sum(r['frame_last_ms']>=r['total_ms'] for r in rr),linear_energy_peak_vs_centroid=dists([r['mel_linear_peak'][0]-r['anchors']['energy_centroid_ms'] for r in rr]),positive_logflux_vs_start=dists([r['mel_positive_logflux_peak'][0]-r['anchors']['nominal_ms'] for r in rr]),C_raw_frame_peak_vs_start=dists([r['C_frame_max'][0]-r['anchors']['nominal_ms'] for r in rr]),fp32_vs_16_argmax_differences=sum(r['C_frame_max'][0]!=r['C_float32_frame_max'][0] for r in rr),prob_precision_change=dists([r['C_frame_max'][1]-r['C_float32_frame_max'][1] for r in rr]),ablation=deltas,model_summary={n:summarize(rr,n) for n in TH})
 srcfiles=[DP/'old_inference_only'/'local_audio.py',DP/'old_inference_only'/'selector.py',DP/'old_inference_only'/'research_v2.py',DP/'old_inference_only'/'model_C.json',EP/'onset-E.last.pt',EP/'threshold-frozen.json',FP/'policy-frozen.json']+[FP/('seed-'+str(s)+'.pt') for s in f.SEEDS]
 result=dict(diagnostics=diagnostics,cases=records,translation=shiftcheck(),reference_train=reference_train(),synthetic_pair_challenge=pair_challenge(),src_sha256={str(q.relative_to(ROOT)):hashlib.sha256(q.read_bytes()).hexdigest() for q in srcfiles},execution_s=round(__import__('time').perf_counter()-start,3),sealed_read=False,real_music_read=False,gpu_started=False)
 save('alignment-report.json',result);print('completed',len(records),'cases',result['execution_s'],'s',flush=True)
if __name__=='__main__':main()
