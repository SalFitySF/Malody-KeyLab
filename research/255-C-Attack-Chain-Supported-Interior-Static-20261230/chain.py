"""Static, interpretable group-level candidate protection. Not physical source truth."""
import numpy as np
from scipy.signal import find_peaks
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from scipy.ndimage import median_filter
CFG=dict(C_threshold=.45,min_gap_ms=30,max_gap_ms=120,anchor_tol_ms=20,min_chain=3,min_edit_chain=4,min_C_fraction=2/3,max_interior_edits=1,relative_novelty=2.,absolute_novelty=.06,min_bands=2,positive_band_floor=.05,peak_prominence=.025,valley_ratio=.60,shape_similarity_max=.80,coherence_fraction=.80,period_tolerance_abs_ms=12,period_tolerance_rel=.20)
def need(v,s):
 if not v:raise ValueError(s)
def acoustic_fronts(mel):
 """Audio-only 10ms multiband novelty and causal precontext. No named
 source and no proven physical independent attack; absence UNKNOWN.
 """
 mel=np.asarray(mel,np.float32);need(mel.ndim==2 and mel.shape[1]==80 and len(mel)>=20 and np.isfinite(mel).all(),'exact pure Mel grid')
 b=mel.reshape(len(mel),8,10).mean(2)
 delta=np.maximum(0,b-np.r_[b[:1],b[:-1]])
 e=delta.mean(1);base=median_filter(delta,size=(9,1),mode='nearest')[np.maximum(0,np.arange(len(delta))-7)]
 # Independent evidence combines relative rise and broad spectral change.
 rel=e/np.maximum(.025,base.mean(1))
 bands=np.sum(delta>=base+CFG['positive_band_floor'],axis=1)
 score=np.log1p(rel)*np.sqrt(np.maximum(e,0))
 peaks=find_peaks(np.r_[-np.inf,score,-np.inf],distance=2,prominence=CFG['peak_prominence'])[0]-1
 peaks=peaks[(peaks>=2)&(peaks<len(mel)-2)&(e[peaks]>=CFG['absolute_novelty'])&(rel[peaks]>=CFG['relative_novelty'])&(bands[peaks]>=CFG['min_bands'])]
 anchors=[dict(t=int(j*10),strength=float(score[j]),flux=float(e[j]),bands=int(bands[j]),rel=float(rel[j]))for j in peaks]
 # Pair evidence based on valley or spectral shape change, not a
 # global fast-note suppression. No negative source truth.
 sep=np.zeros((len(peaks),len(peaks)),bool)
 for i in range(len(peaks)-1):
  a=int(peaks[i]);c=int(peaks[i+1]);v=float(np.min(e[a:c+1]));r=float(v/max(1e-9,min(e[a],e[c])))
  sim=float(delta[a]@delta[c]/max(1e-9,np.linalg.norm(delta[a])*np.linalg.norm(delta[c])))
  sep[i,i+1]=r<=CFG['valley_ratio']or sim<=CFG['shape_similarity_max']
 return anchors,sep
def assign(t,anchors):
 t=np.asarray(t,np.int64);a=np.array([q['t']for q in anchors],np.int64)
 need(np.all(np.diff(t)>0)and np.all(np.diff(a)>0),'exact strictly increasing original times and physical proposal times')
 if not len(a)or not len(t):return []
 # Sparse exact bipartite matching: unique dummy per anchor, penalty
 # dominates maximum total true-distance cost for any song length.
 tol=CFG['anchor_tol_ms'];pen=(tol+2)*(len(a)+1)
 rr=[];cc=[];vv=[]
 for i,aa in enumerate(a):
  lo,hi=np.searchsorted(t,[aa-tol,aa+tol],side='left');hi=np.searchsorted(t,aa+tol,side='right')
  for j in range(lo,hi):rr.append(i);cc.append(j);vv.append(float(abs(aa-t[j]))+1.+j*1e-9)
  rr.append(i);cc.append(len(t)+i);vv.append(float(pen))
 mat=csr_matrix((vv,(rr,cc)),shape=(len(a),len(t)+len(a)))
 ii,jj=min_weight_full_bipartite_matching(mat);pairs=sorted([(int(i),int(j))for i,j in zip(ii,jj)if j<len(t)])
 # For ordered times absolute distance is Monge; uncross equal-cost
 # solutions by sorting matched endpoints. This cannot add support or
 # invent a clock; verify exact tolerance/no larger total distance.
 i=[q[0]for q in pairs];j=sorted(q[1]for q in pairs);out=list(zip(i,j))
 need(all(abs(a[x]-t[y])<=tol for x,y in out)and sum(abs(a[x]-t[y])for x,y in out)<=sum(abs(a[x]-t[y])for x,y in pairs),'valid ordered minimum-distance matching')
 return out
def period_coherence(gaps):
 """Fit local interval relation from observed positive times only.
 Gap ratios 1 or 2 permit genuine missing rhythmic positions but never
 synthesize a hit. Weak/irregular clusters are abstentions.
 """
 x=np.asarray(gaps,float);need(len(x)>0 and np.all(x>0),'observed intervals')
 cand=np.unique(np.r_[x,x/2]);cand=cand[(cand>=CFG['min_gap_ms'])&(cand<=CFG['max_gap_ms'])]
 if not len(cand):return 0.,None
 best=None
 for per in cand:
  res=np.minimum(abs(x-per),abs(x-2*per));ok=res<=max(CFG['period_tolerance_abs_ms'],CFG['period_tolerance_rel']*per)
  val=(float(ok.mean()),-float(res.mean()),float(per))
  if best is None or val>best[0]:best=(val,float(per))
 return best[0][0],best[1]
def episodes(t,anchors,sep):
 t=np.asarray(t,np.int64);pair=assign(t,anchors);groups=[];cur=[]
 for ai,ci in pair:
  if cur:
   prev,pc=cur[-1];gap=int(t[ci]-t[pc])
   # Only consecutive independent evidence in physical front proposals;
   # unmatched intermediate anchor introduces uncertainty, not bridged.
   if ai!=prev+1 or not sep[prev,ai] or not(CFG['min_gap_ms']<=gap<=CFG['max_gap_ms']):
    groups.append(cur);cur=[]
  cur.append((ai,ci))
 if cur:groups.append(cur)
 out=[]
 for cur in groups:
  ix=[j for i,j in cur]
  if len(ix)<CFG['min_chain']:continue
  coherence,period=period_coherence(np.diff(t[ix]))
  out.append(dict(indices=ix,anchor_indices=[i for i,j in cur],first_ms=int(t[ix[0]]),last_ms=int(t[ix[-1]]),coherence=coherence,period_ms=period,accepted=coherence>=CFG['coherence_fraction']))
 return out
def decide(t,C,anchors,sep):
 t=np.asarray(t,np.int64);C=np.asarray(C,float)
 need(t.shape==C.shape and np.isfinite(C).all()and np.all(np.diff(t)>0),'fixed candidate clock/scores')
 base=C>=CFG['C_threshold'];out=base.copy();added=[];rows=[]
 for g in episodes(t,anchors,sep):
  ix=g['indices'];holes=[k for k in range(1,len(ix)-1)if not base[ix[k]]]
  why='support-only/UNKNOWN'
  if g['accepted']and len(ix)>=CFG['min_edit_chain']and base[ix[0]]and base[ix[-1]]and np.mean(base[ix])>=CFG['min_C_fraction']and 1<=len(holes)<=CFG['max_interior_edits']:
   # Must be an interior isolated missing hypothesis with both immediate
   # observed neighbours already C-selected. Never infer missing clocks.
   if all(base[ix[j-1]]and base[ix[j+1]]for j in holes):
    for j in holes:out[ix[j]]=True;added.append(ix[j])
    why='supported interior repair hypothesis'
  # Stop extension at actual last observed supported candidate. Do not
  # extrapolate period to a ghost or drop existing C outside episode.
  row=dict(g,existing_C=int(base[ix].sum()),added=[i for i in ix if out[i]and not base[i]],decision=why,stop_extension_ms=g['last_ms'])
  rows.append(row)
 need(np.all(~base|out)and np.array_equal(np.flatnonzero(out&~base),np.array(sorted(added),dtype=np.int64)),'preserve every original C candidate')
 for i in added:
  need(any(i in r['added'] and r['first_ms']<t[i]<r['last_ms'] and r['accepted']for r in rows),'strict internal observed hypothesis only')
 return dict(base=base,selected=out,added=np.array(sorted(added),np.int64),episodes=rows,unknown_C_outside_supported=np.flatnonzero(base&~np.isin(np.arange(len(t)),np.asarray([i for r in rows if r['accepted']for i in r['indices']],np.int64))),no_C_deleted=True)
