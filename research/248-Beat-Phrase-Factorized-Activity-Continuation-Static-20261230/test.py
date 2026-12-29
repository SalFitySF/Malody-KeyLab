import json,types,numpy as np,torch
import factor as f
torch.manual_seed(24801);torch.set_num_threads(2);T=[]
def ck(n,v):assert v,n;T.append(n)
J=f.Joint();F=f.Factorized();ck('exact same architecture parameter count',sum(x.numel()for x in J.parameters())==sum(x.numel()for x in F.parameters())==281960)
w=f.sample_weights(['complete','complete','rest','partial'],90,10);ck('true complete native REST prior corrected, partial capped',abs(sum(w)-1)<1e-10 and abs(w[2]/sum(w[:3])-.10)<1e-10 and w[3]==.25)
ck('no missing REST class fabricated',f.sample_weights(['complete','complete','complete','partial'],100,0)==[.25,.25,.25,.25])
c=f.p.Clock([(0,'500'),(1000,'400')]);C=f.p.phrase_candidates(c,0,[(1,1000),(2,1012),(3,1100),(4,1150)])
m=np.random.default_rng(1).normal(-10,.3,(500,80)).astype(np.float32);g,v=f.p.grid_features(c,0,m,np.zeros(500,np.float32),5000);cf,ix=f.p.candidate_features(C,np.full(4,.8),np.ones((4,4)),0,v);G=torch.tensor(g);V=torch.tensor(v);CF=torch.tensor(cf);I=torch.tensor(ix)
ck('same-tick or rapid original ms never moved',C[0]['t_ms']==1000 and C[1]['t_ms']==1012 and C[0]['tick']<=C[1]['tick'])
for net in (J,F):
 l=net.complete_teacher(G,V,CF,I,['REST']);ck('true author-empty native REST full supervision '+type(net).__name__,torch.isfinite(l))
 l=net.complete_teacher(G,V,CF,I,[0,1,2,3,'STOP']);l.backward();ck('complete fast sequence finite gradient '+type(net).__name__,torch.isfinite(l)and all(x.grad is None or torch.isfinite(x.grad).all()for x in net.parameters()))
F.zero_grad(set_to_none=True);l=F.partial_teacher(G,V,CF,I,[1]);l.backward();ck('one matched partial active positive, no continue terminal/count direct gradient',F.end.weight.grad[0].abs().sum()>0 and F.end.weight.grad[1].abs().sum()==0 and F.count.weight.grad is None)
F.zero_grad(set_to_none=True);l=F.partial_teacher(G,V,CF,I,[0,3]);l.backward();ck('known later partial event supplies positive continuation only, count masked',F.end.weight.grad[1].abs().sum()>0 and F.count.weight.grad is None)
s=torch.tensor([.2,99.,-.4,-100.],requires_grad=True);loss=f.pos_subsequence(s,[0,2]);loss.backward();ck('unknown candidate logits excluded from direct censored gradient',s.grad[1]==0 and s.grad[3]==0)
try:F.partial_teacher(G,V,CF,I,[1,'STOP']);raise AssertionError('fake partial stop')
except ValueError:ck('missing reference never partial false STOP',True)
h,st,count=F.encode(G,V,CF,I);E=h.new_empty((0,h.shape[1]));ck('empty candidate pool returns REST regardless active',F.natural_from(E,st)==['REST'])
with torch.no_grad():
 F.end.weight.zero_();F.end.bias.copy_(torch.tensor([-10.,10.]));ck('inactive true REST even many candidates',F.natural_from(h,st)==['REST'])
 F.end.bias.copy_(torch.tensor([10.,-10.]));o=F.natural_from(h,st);ck('active plus genuine stop after first, no forced fill',len(o)==2 and o[-1]=='STOP')
 F.end.bias.copy_(torch.tensor([10.,10.]));old=F.actions
 def actions(self,h,s,last):
  z=-torch.arange(len(h),device=h.device,dtype=h.dtype);return z.masked_fill(torch.arange(len(h),device=h.device)<=last,-torch.inf)
 F.actions=types.MethodType(actions,F);ck('all legal fast events can continue, no hard quantity',F.natural_from(h,st)==[0,1,2,3,'STOP']);F.actions=old
print(json.dumps(dict(passed=len(T),tests=T,numeric_only=True,no_real_sources_labels_or_training=True),indent=2))
