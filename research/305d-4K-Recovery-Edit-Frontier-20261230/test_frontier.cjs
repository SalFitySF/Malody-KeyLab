'use strict';
const {strict:assert}=require('assert');
const {frontier:F}=require('./frontier.cjs');
const P=m=>[0,1,2,3].filter(k=>m&1<<k).length;
const single=(t,k)=>({t,m:1<<k});
const rows=(ls,dt=40)=>ls.map((l,i)=>single(i*dt,l));
function independent(a,opt){
 const {T,budget,hand,first=0,last=a.length-1}=opt;
 let low=Infinity,lowEdits=Infinity,orig=null,shortCount=null;const b=Array(budget+1).fill(Infinity);
 const lanes=[[],[],[],[]];
 // Enumerate full configurations; do not merge states or prune by cost.
 function go(i,n){
   if(i===a.length){
     let z=0,j=0;
     for(const lane of lanes)for(let h=1;h<lane.length;h++){
       const gap=lane[h][0]-lane[h-1][1];if(gap<=0)return;
       z+=Math.max(0,T-gap); if(gap<T)j++;
     }
     for(let k=n;k<=budget;k++)b[k]=Math.min(b[k],z);
     if(z<low || z===low&&n<lowEdits){low=z;lowEdits=n;}
     if(!n){orig=z;shortCount=j;}return;
   }
   const r=a[i];
   for(let m=1;m<16;m++){
     if((i<first||i>last)&&m!==r.m || P(m)!==P(r.m) || hand&&P(m&3)!==P(r.m&3))continue;
     let lock=r.fixed||0;
     for(let l=0;l<4;l++)if(r.ends?.[l]!=null)lock|=1<<l;
     if((m&lock)!==lock)continue;
     for(let l=0;l<4;l++)if(m&1<<l)lanes[l].push([r.t,r.ends?.[l]??r.t]);
     go(i+1,n+P(m&~r.m));
     for(let l=0;l<4;l++)if(m&1<<l)lanes[l].pop();
   }
 }
 go(0,0);return {actual:orig,shortCount,floor:low,minEditsForFloor:lowEdits,bestByBudget:b};
}
const compare=(a,o)=>assert.deepEqual(F(a,o),independent(a,o));
assert.deepEqual(F([],{T:65,budget:2}).bestByBudget,[0,0,0]);
const a=rows([0,2,1,3,0,2,1,3]),b=rows([0,2,0,2,1,3,1,3]);
assert.equal(F(a,{T:100,hand:true}).actual,0);
assert.equal(F(b,{T:100,hand:true}).actual,80);
assert.equal(F(b,{T:100,hand:true}).floor,0);
for(const T of [65,80,100,130])compare(b,{T,budget:2,hand:true});
// Single movable event, real context on both sides: moving the risk downstream cannot improve total cost.
const edge=[single(0,0),single(0+80,0),single(160,1)];
assert.equal(F(edge,{first:1,last:1,T:100,hand:true,budget:1}).floor,20);
assert.equal(F(edge.slice(0,2),{first:1,last:1,T:100,hand:true,budget:1}).floor,0);
// Ties, exact gap boundary, locked heads, late release against future fixed notes.
const held=[{t:0,m:1,ends:[150,null,null,null]},single(30,1),single(90,2),single(155,0),{t:170,m:10,fixed:2},single(240,1)];
for(const hand of [true,false])for(const T of [65,130])for(const [first,last]of[[0,5],[1,4],[3,3]])compare(held,{T,budget:2,hand,first,last});
assert.equal(F([single(0,0),single(65,0)],{T:65}).shortCount,0);
assert.equal(F([single(0,0),single(64,0)],{T:65}).shortCount,1);
assert.throws(()=>F([held[0],single(150,0)],{T:100}));
assert.throws(()=>F([{t:1,m:1,fixed:2}],{T:100}));
assert.throws(()=>F([{t:1,m:1,ends:[1,null,null,null]}],{T:100}));
assert.throws(()=>F([{t:1,m:1},{t:1,m:2}],{T:100}));
assert.throws(()=>F([{t:0,m:3},{t:10,m:12}],{T:100,budget:2,hand:false,stateLimit:1}));
// Seeded independent full enumeration: variable chord width, frozen subset, prior/suffix policy.
let rep=0,s=305042;const rnd=()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s;};
for(let i=0;i<90;i++){
 const n=3+(rnd()%4),q=[];let t=0;
 for(let j=0;j<n;j++){const m=1+((rnd()>>>11)%15);q.push({t,m,fixed:(rnd()>>>11)%4===0?m:0});t+=20+((rnd()>>>11)%120);}
 const f=(rnd()>>>6)%n,l=f+(rnd()>>>6)%(n-f);
 for(const hand of [true,false]){const o={T:[65,80,100,130][(rnd()>>>10)%4],budget:3,hand,first:f,last:l};compare(q,o);rep++;}
}
const g=F(b,{T:100,hand:true,budget:4});console.log(JSON.stringify({ok:true,randomExact:rep,synthetic:{robustControl:F(a,{T:100,budget:4}),clustered:g}}));
