// Cleans what the thinking agents saved before the page shows it. AGPL-3.0-only.
import {safeURL} from './data.mjs?v=17';
const T=(x,n=1200)=>typeof x==='string'?x.slice(0,n):'',N=x=>Number.isFinite(x)?x:null,list=x=>Array.isArray(x)?x:[];
export const people={lead:'Lead',skeptic:'Skeptic',airspace:'Airspace',shipping:'Shipping',energy:'Energy',metals:'Metals',food:'Food',security:'Security',policy:'Government',economy:'Economy',industry:'Industry',leaders:'Leaders',hazards:'Disasters'};
const used=x=>list(x).map(u=>({id:T(u?.id,200),title:T(u?.title,240),url:safeURL(u?.url)})).filter(u=>u.title);
export function thoughts(f){
 const talks=list(f?.talks).filter(t=>T(t?.question)&&T(t.conclusion)&&N(t.at)).map(t=>({at:t.at,question:T(t.question),why:T(t.why),conclusion:T(t.conclusion),status:['established','likely','possible','no link found','unknown'].includes(t.status)?t.status:'possible',effect:T(t.effect),watch:T(t.watch),about:list(t.about).filter(x=>typeof x==='string'),used:used(t.used),turns:list(t.turns).filter(x=>T(x?.text)&&people[x.from]&&people[x.to]).map(x=>({from:x.from,to:x.to,kind:T(x.kind,20),text:T(x.text),at:N(x.at)||t.at,confidence:T(x.confidence,10),changed:T(x.changed,10)}))}));
 return {at:N(f?.at)||0,model:T(f?.model,60),talks,desk:f?.desk?.metrics?f.desk:null};
}
