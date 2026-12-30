'use strict';
// Recovery slack frontier; aggregate geometry, no audio, chart output or editing.
// t/end/T share one nonnegative integer tick clock (microseconds recommended).
const pc = n => (n&1) + ((n>>1)&1) + ((n>>2)&1) + ((n>>3)&1);
const valid = (p,msg) => { if(!p) throw Error(msg); };
const MISSING = -1e12, LANES=[0,1,2,3], MASKS=Array.from({length:15},(_,i)=>i+1);
function normalized(input) {
  valid(Array.isArray(input)&&input.length<=20000,'row limit');
  let prev=-1, e=[MISSING,MISSING,MISSING,MISSING];
  return input.map(r=>{
    valid(r && Number.isSafeInteger(r.t)&&r.t>=0&&r.t<=86400e6&&r.t>prev,'clock');
    valid(Number.isInteger(r.m)&&r.m>0&&r.m<16,'row mask'); prev=r.t;
    const f=r.fixed??0, ends=r.ends??[null,null,null,null];
    valid(Number.isInteger(f)&&f>=0&&f<=15&&(f&r.m)===f,'fixed mask');
    valid(Array.isArray(ends)&&ends.length===4,'ends');
    let fixed=f;
    for(const l of LANES){
      const bit=1<<l;
      if(ends[l]!==null){
        valid((r.m&bit)&&Number.isSafeInteger(ends[l])&&ends[l]>r.t&&ends[l]<=86400e6,'LN end'); fixed|=bit;
      }
      if(r.m&bit){valid(e[l]<r.t,'same-column overlap/tail-rehead at exact equality');e[l]=ends[l]??r.t;}
    }
    return {t:r.t,m:r.m,f:fixed,ends:[...ends]};
  });
}
function step(e,m,r,T){
 const next=e.slice();let cost=0,count=0;
 for(const l of LANES) if(m>>l&1){
   if(e[l]>=r.t)return null;
   const debt=Math.max(0,T-(r.t-e[l]));cost+=debt;count+= +(debt>0);
   next[l]=r.ends[l]??r.t;
 }
 return {next,cost,count};
}
// for N selected consecutive rows compute exact reductions of the FULL objective:
// score all affected fixed suffix heads; first row uses the actual four incoming releases.
function frontier(input,{T,budget=3,hand=true,first=0,last=input.length-1,stateLimit=200000}={}){
 const a=normalized(input);valid(Number.isSafeInteger(T)&&T>0&&T<=1e6,'T (use within 1e6 ticks)');
 valid(Number.isInteger(budget)&&budget>=0&&budget<=12&&typeof hand==='boolean'&&Number.isInteger(stateLimit)&&stateLimit>0,'options');
 valid(Number.isInteger(first)&&Number.isInteger(last)&&((a.length===0&&first===0&&last===-1)||(0<=first&&first<=last&&last<a.length)),'bounds');
 const E=[MISSING,MISSING,MISSING,MISSING];
 if(!a.length)return {actual:0,shortCount:0,floor:0,minEditsForFloor:0,bestByBudget:Array(budget+1).fill(0)};
 let actual=0,shortCount=0,incoming=E.slice(),past=0,suffix=last+1;
 while(suffix<a.length&&a[suffix].t-a[last].t<T)suffix++;
 let e=E;
 for(let i=0;i<a.length;i++){
   if(i===first)incoming=e.slice();
   const q=step(e,a[i].m,a[i],T); e=q.next;actual+=q.cost;shortCount+=q.count;
   if(i<first||i>=suffix)past+=q.cost;
 }
 function run(unbounded){
   let dp=new Map([['start',{e:incoming,b:0,c:0}]]);
   for(let i=first;i<suffix;i++){
     const r=a[i], next=new Map(), nextT=a[i+1]?.t??Infinity;
     const opts=i>last?[r.m]:MASKS.filter(m=>pc(m)===pc(r.m)&&(m&r.f)===r.f&&(!hand||pc(m&3)===pc(r.m&3)));
     for(const v of dp.values())for(const m of opts){
       const b=v.b+pc(m&(~r.m));if(!unbounded&&b>budget)continue;
       const q=step(v.e,m,r,T);if(!q)continue;
       const ne=q.next.map(x=>x<=nextT-T?MISSING:x);
       const k=ne.join(',')+(unbounded?'':';'+b), c=v.c+q.cost, old=next.get(k);
       if(!old||c<old.c||(c===old.c&&b<old.b))next.set(k,{e:ne,b,c});
     }
     valid(next.size>0&&next.size<=stateLimit,'state limit exceeded/no feasible geometry');dp=next;
   }
   return [...dp.values()];
 }
 const V=run(false),U=run(true);let floor=Infinity,minEditsForFloor=Infinity;
 for (const x of U){if(x.c<floor||(x.c===floor&&x.b<minEditsForFloor)){floor=x.c;minEditsForFloor=x.b;}}
 const bestByBudget=Array(budget+1).fill(Infinity);
 for(const x of V)for(let i=x.b;i<=budget;i++)bestByBudget[i]=Math.min(bestByBudget[i],x.c+past);
 floor+=past;valid(bestByBudget[0]===actual&&floor<=bestByBudget.at(-1),'invariant');
 return {actual,shortCount,floor,minEditsForFloor,bestByBudget};
}
module.exports={frontier,normalized};
