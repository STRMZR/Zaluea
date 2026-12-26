// Reads every feed directly, finds releases that are new since the last run, and queues each one for its manager. AGPL-3.0-only.
import {activeRows,eligible} from '../hosted/data.mjs';
import fs from 'node:fs';
import * as F from '../meridian/feeds.mjs';
import {compile,tracks} from '../meridian/reviewer.mjs';
import {locate} from './places.mjs';
import {signature} from '../meridian/track.mjs';
const track=new Map(tracks.flatMap(t=>t.roles.map(r=>[r,t.id]))),skip=new Set(['Flight samples','Coastal AIS']);
// Pure: turns compiled facts into releases not seen before. Kept separate so it can be tested.
function candidates(facts){
 const passages=facts.filter(f=>f.role==='Tanker transits'&&!f.stale);
 const list=facts.filter(f=>!f.stale&&!skip.has(f.role)&&f.role!=='Tanker transits'&&!/hurricane season runs/i.test(f.title));
 // PortWatch publishes all passages together, so they are one release.
 if(passages.length){const at=Math.max(...passages.map(f=>f.at));list.push({...passages[0],id:'IMF-'+new Date(at).toISOString().slice(0,10),at,priority:Math.max(...passages.map(f=>f.priority)),title:'PortWatch daily tanker counts for '+passages.length+' passages',remarks:passages.sort((a,b)=>b.priority-a.priority).map(f=>f.title).join('. ')})}
 return list;
}
export function newReleases(state,facts,now=Date.now()){
 const seen=state.seen??={},first=!Object.keys(seen).length,out=[];
 for(const f of candidates(facts)){
  const sig=signature(f),was=seen[f.id];
  if(was?.sig===sig){was.last=now;continue}
  seen[f.id]={sig,last:now};
  if(first&&(now-f.at>6*36e5||f.role==='Airport disruptions'))continue; // The first run sets a baseline instead of reviewing a day of old notices.
  if(was&&(f.role==='Airport disruptions'||['superseded','cancelled'].includes(f.status)))continue; // The replacing notice is its own release.
  out.push({id:f.id,track:track.get(f.role),role:f.role,kind:was?'Updated':'New',title:f.title,remarks:f.remarks||f.description||'',status:f.status,replaces:f.replaces,was:f.was,priority:f.priority,releasedAt:f.at,ends:f.end,seenAt:now,url:f.url});
 }
 for(const [k,v] of Object.entries(seen))if(now-v.last>14*864e5)delete seen[k];
 return out;
}
async function main(dir){
 const now=Date.now(),min=60000,day=F.dateKey(now),wait=ms=>new Promise(r=>setTimeout(r,ms));
 fs.mkdirSync(dir,{recursive:true});
 const load=(f,d)=>{try{return JSON.parse(fs.readFileSync(dir+'/'+f,'utf8'))}catch{return d}},store=(f,v)=>fs.writeFileSync(dir+'/'+f,JSON.stringify(v));
 const format=2; // Raise when parsing changes, so old text is not re-queued as updates.
 let state=load('state.json',{}),queue=load('queue.json',[]);if(state.format!==format){state={format,sources:{},history:{},seen:{}};queue=[]}
 async function get(url){
  const r=await fetch(url,{signal:AbortSignal.timeout(40000),headers:{'User-Agent':'MeridianPersonal/1.0',...(url.includes('digitraffic.fi')?{'Digitraffic-User':'MeridianPersonal/1.0'}:{})}});
  if(!r.ok)throw Error('HTTP '+r.status);const b=await r.text();if(b.length>25e6)throw Error('Size limit');return b;
 }
 async function task(k,period,fn){
  const s=state.sources[k]??={};s.period=Math.max(period,30*min);
  if(s.fetched&&!s.error&&now-s.fetched<period-min)return;
  try{Object.assign(s,{value:await fn(),fetched:Date.now(),error:null})}catch(e){s.error=String(e.cause?.code||e.message).slice(0,120)}
 }
 await Promise.all([
  task('faa',0,async()=>{
   const old=state.sources.faa?.value||[],prior=new Map(old.map(x=>[x.key,x])),rows=F.advisories(await get(F.listURL(day)),day);
   for(const x of old)if(!x.key.startsWith(day)&&(x.end?x.end>now:now-x.at<864e5))rows.push(x);
   for(const x of rows){const p=prior.get(x.key);if(p?.title===x.title)for(const f of ['remarks','reason','extension','changes','start','end','read'])x[f]??=p[f]}
   const want=/RQD|RMD|CLOSURE|GROUND STOP|GROUND DELAY|AIRSPACE FLOW|DELAYS|SUSPENSION|CAPPING|DROP TIMES|CHANGE OF DESTINATION|CNX|CANCEL/i;
   for(const x of rows.filter(x=>x.read!==3&&want.test(x.title)&&(!x.end||x.end>now)).sort((a,b)=>b.at-a.at).slice(0,25)){
    try{const html=await get(x.url),{from,until,...more}=F.details(html,x.key.slice(0,10));Object.assign(x,more,{read:3});if(!/RQD \/|GROUND DELAY|AIRSPACE FLOW/.test(x.title))x.raw=html.slice(Math.max(0,html.search(/<pre/i))).slice(0,1500);if(from<until){x.start??=from;x.end??=until}}catch{}
    await wait(700);
   }
   return rows;
  }),
  ...[['nas',0,F.nas],['hazards',0,F.rss],['storms',0,F.rss],['policy',0,F.rss],['transport',0,F.rss],['world',0,F.rss],['shipping',0,F.rss],['register',60*min,s=>F.register(JSON.parse(s))],['transits',360*min,F.transits]].map(([k,p,f])=>task(k,p,async()=>f(await get(F.feeds[k])))),
  (async()=>{for(const c of Object.keys(F.series)){await task(c,60*min,async()=>F.oil(await get(F.oilURL(c)),c));await wait(700)}})()
 ]);
 const view=compile(state,Date.now()),fresh=newReleases(state,view.facts).map(f=>({...f,...locate(f,state.sources.hazards?.value)}));
 // Everything in force right now, for the map.
 // Keep what a replaced notice said, so the change can be stated from the source.
 const notices=new Map((state.sources.faa?.value||[]).map(x=>['FAA-'+x.key,x]));
 for(const f of view.facts){const p=notices.get(f.replaces);if(p)f.was={num:p.num,ends:p.end,title:p.title,basis:f.basis||'stated'}}
 const current={at:Date.now(),items:candidates(view.facts).filter(f=>!f.stale&&!['superseded','cancelled'].includes(f.status)&&!skip.has(f.role)).map(f=>({id:f.id,track:track.get(f.role),role:f.role,title:f.title,remarks:f.remarks||f.description||'',status:f.status,replaces:f.replaces,was:f.was,priority:f.priority,releasedAt:f.at,ends:f.end,url:f.url,...locate(f,state.sources.hazards?.value)})).filter(r=>eligible(r))};
 store('current.json',current);
 queue=activeRows(current,[...fresh,...queue]);store('queue.json',queue);store('state.json',state);
 const health=Object.fromEntries(Object.entries(state.sources).map(([k,s])=>[k,{fetched:s.fetched,error:s.error,items:Array.isArray(s.value)?s.value.length:s.value?1:0}]));store('health.json',{at:Date.now(),health});
 for(const [k,h] of Object.entries(health))console.log((h.error?'FAIL ':'ok   ')+k+' '+(h.error||h.items+' items'));
 console.log(fresh.length+' new releases, '+queue.length+' waiting for review');
}
if(process.argv[1]===new URL(import.meta.url).pathname)await main(process.argv[2]||'data');
