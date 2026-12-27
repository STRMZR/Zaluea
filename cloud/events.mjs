// One organized record of macro events: what happened, where, which manager owns it, how much it matters and what it could move. AGPL-3.0-only.
import fs from 'node:fs';
import {kept,owner,weigh} from './macro.mjs';
import {digest} from '../meridian/track.mjs';
import {point,region,where} from './world.mjs';
import {shock,label} from './market.mjs';
import {bea,upcoming} from './sources.mjs';
import {safeURL} from '../hosted/data.mjs';
const day=864e5,keep={Major:60,Significant:30,Minor:4};
export const effects=r=>Object.entries(shock(r)?.m||{}).filter(([,v])=>Math.abs(v)>=.15).sort((a,b)=>Math.abs(b[1])-Math.abs(a[1])).slice(0,4).map(([k,v])=>({k,name:label(k),dir:Math.sign(v),big:Math.abs(v)>=.45}));
export function record(old=[],reports=[],now=Date.now(),search=null){
 const by=new Map(old.map(e=>[e.id,e]));
 for(const r of reports){
  if(['FAA routing','Airport disruptions'].includes(r.role)||/^Green/.test(r.title))continue;const w=weigh(r),web=search?.done?.['ev:'+r.id],spot=where(r.title),p=spot?point(spot.name):r.home?point(r.home):null,was=by.get(r.id),title=String(r.headline||r.title).slice(0,200);
  const lat=p?.lat??r.lat,lon=p?.lon??r.lon;by.set(r.id,{id:r.id,title,url:safeURL(r.url),role:r.role,track:owner(r,{'Central bank':'economy','Official statements':'economy','Sanctions and export controls':'policy','Company data':'industry','Canal notices':'vessels','Leader posts':'leaders','Leader statements':'leaders'}[r.role]||r.track),place:p?.place||r.place||'',region:region(lat,lon),at:r.releasedAt,seen:was?.seen||now,score:w.score,level:w.level,why:w.why,moves:effects(r),...(web?.at?{outlets:web.outlets,...(web.denial?{denial:web.denial}:{})}:{})});
 }
 // The same story from two feeds is kept once, with the higher score.
 const out=[];for(const e of [...by.values()].filter(e=>now-e.at<keep[e.level]*day&&e.at<=now+day).sort((a,b)=>b.score-a.score||b.at-a.at)){const w=new Set(e.title.toLowerCase().match(/[a-z]{4,}/g)||[]);if(out.some(x=>{if(Math.abs(x.at-e.at)>2*day)return false;const y=x.title.toLowerCase().match(/[a-z]{4,}/g)||[];const n=y.filter(z=>w.has(z)).length;return n>=4&&n/Math.min(y.length,w.size)>=.7}))continue;out.push(e)}
 return out.slice(0,700).sort((a,b)=>b.at-a.at);
}
if(process.argv[1]===new URL(import.meta.url).pathname){
 const dir=process.argv[2]||'data',load=(f,d)=>{try{return JSON.parse(fs.readFileSync(dir+'/'+f,'utf8'))}catch{return d}},old=load('events.json',{}),state=load('state.json',{}),
  // Official feeds list weeks of past items, so the record starts with real history instead of an empty page.
  now=Date.now(),past=Object.entries(state.sources||{}).filter(([,s])=>s.macro&&Array.isArray(s.value)).flatMap(([k,s])=>s.value.filter(x=>now-x.at<30*day).map(x=>({id:k+'-'+digest((x.url||'')+x.title),title:x.title,url:x.url,role:s.macro.role,remarks:[x.summary,s.macro.from].filter(Boolean).join(' '),homeSize:s.macro.size,home:s.macro.home,releasedAt:x.at}))),
  events=record((old.events||[]).filter(e=>e.at<=now&&!(state.sources?.[e.id.split('-')[0]]?.macro&&now-e.at<30*day)&&(e.role!=='World news'||kept({role:e.role,title:e.title}))),[...past,...load('reports.json',[])],now,load('search.json',null)),count={};for(const e of events)count[e.track]=(count[e.track]||0)+1;
 fs.writeFileSync(dir+'/events.json',JSON.stringify({at:Date.now(),events,upcoming:upcoming(state.sources?.bea?.value||[])}));console.log('Events:',events.length,JSON.stringify(count),'| major:',events.filter(e=>e.level==='Major').map(e=>e.score+' '+e.title.slice(0,70)).slice(0,8).join(' | '));
}
