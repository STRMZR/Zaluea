// Reads every feed directly, finds releases that are new since the last run, and queues each one for its manager. AGPL-3.0-only.
import {activeRows,eligible} from '../hosted/data.mjs';
import fs from 'node:fs';
import * as F from '../meridian/feeds.mjs';
import {compile,tracks} from '../meridian/reviewer.mjs';
import {locate} from './places.mjs';
import {gdelt,gdeltDue} from './gdelt.mjs';
import {refresh} from './prices.mjs';
import {load as loadNews,save as saveNews} from './news.mjs';
import {firstReport} from './gdelt.mjs';
import {kept,owner} from './macro.mjs';
import {bea,sources} from './sources.mjs';
import {signature} from '../meridian/track.mjs';
const track=new Map(tracks.flatMap(t=>t.roles.map(r=>[r,t.id]))),skip=new Set(['Flight samples','Coastal AIS']);
// Pure: turns compiled facts into releases not seen before. Kept separate so it can be tested.
function candidates(facts){
 const passages=facts.filter(f=>f.role==='Tanker transits'&&!f.stale);
 const list=facts.filter(f=>!f.stale&&!skip.has(f.role)&&f.role!=='Tanker transits'&&!/hurricane season runs/i.test(f.title)&&kept(f));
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
  out.push({id:f.id,track:owner(f,track.get(f.role)),role:f.role,kind:was?'Updated':'New',title:f.title,remarks:f.remarks||f.description||'',status:f.status,replaces:f.replaces,was:f.was,priority:f.priority,releasedAt:f.at,ends:f.end,seenAt:now,url:f.url,...(f.since?{since:f.since}:{}),...(f.home?{home:f.home}:{}),...(f.homeSize!=null?{homeSize:f.homeSize}:{})});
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
 const agent=url=>({'User-Agent':'MeridianPersonal/1.0',...(url.includes('digitraffic.fi')?{'Digitraffic-User':'MeridianPersonal/1.0'}:{})}),parser=4; // Raise parser when a feed is read differently, so unchanged pages are read again.
 let asked=0,saved=0;
 // Sends back the tag a source gave last time, so an unchanged page costs it almost nothing. Returns null when nothing changed.
 async function get(url,s){
  if(s&&s.parser!==parser){delete s.tags;s.parser=parser}
  const tags=s?.url===url?s.tags:null;asked++;
  const r=await fetch(url,{signal:AbortSignal.timeout(40000),headers:{...agent(url),...(tags?.etag?{'If-None-Match':tags.etag}:{}),...(tags?.modified?{'If-Modified-Since':tags.modified}:{})}});
  const h=k=>r.headers.get(k),fresh=/no-(?:store|cache)/i.test(h('cache-control')||'')?0:Math.max(0,+(h('cache-control')?.match(/max-age=(\d+)/)?.[1]||0)-+(h('age')||0));
  if(s&&(r.ok||r.status===304)){s.url=url;s.hold=Math.max(fresh*1000,s.ttl||0)}
  if(r.status===304){saved++;return null}
  if(r.status===429||r.status===503){if(s)s.hold=Math.max((+h('retry-after')||0)*1000,15*min);throw Error('Asked to slow down')}
  if(!r.ok)throw Error('HTTP '+r.status);const b=await r.text();if(b.length>25e6)throw Error('Size limit');
  if(s){s.tags={etag:h('etag'),modified:h('last-modified')};s.ttl=Math.min(60,+(b.slice(0,5000).match(/<ttl>(\d+)<\/ttl>/)?.[1]||0))*min;s.hold=Math.max(s.hold,s.ttl)}
  return b;
 }
 const download=async url=>{asked++;const r=await fetch(url,{signal:AbortSignal.timeout(60000),headers:agent(url)});if(!r.ok)throw Error('HTTP '+r.status);const b=Buffer.from(await r.arrayBuffer());if(b.length>6e7)throw Error('Size limit');return b};
 // Each source is asked no more often than it publishes: our own minimum, its cache time or its stated ttl, whichever is longest.
 async function task(k,period,fn){
  const s=state.sources[k]??={};s.period=Math.max(period,30*min);
  if(s.next&&now<s.next-45000&&s.parser===parser)return;
  s.parser??=0;s.hold=0;
  try{const v=await fn(s);if(v!=null)s.value=v;s.fetched=Date.now();s.error=null}catch(e){delete s.tags;s.error=String(e.cause?.code||e.message).slice(0,300)}
  s.parser=parser;s.next=now+Math.min(Math.max(period,s.hold||0),Math.max(period,60*min));
 }
 await Promise.all([
  task('faa',3*min,async()=>{
   const old=state.sources.faa?.value||[],prior=new Map(old.map(x=>[x.key,x])),rows=F.advisories(await get(F.listURL(day)),day);
   for(const x of old)if(!x.key.startsWith(day)&&(x.end?x.end>now:now-x.at<864e5))rows.push(x);
   for(const x of rows){const p=prior.get(x.key);if(p?.title===x.title)for(const f of ['remarks','reason','extension','changes','start','end','read','flow'])x[f]??=p[f]}
   const want=/RQD|RMD|CLOSURE|GROUND STOP|GROUND DELAY|AIRSPACE FLOW|DELAYS|SUSPENSION|CAPPING|DROP TIMES|CHANGE OF DESTINATION|CNX|CANCEL/i;
   for(const x of rows.filter(x=>x.read!==4&&want.test(x.title)&&(!x.end||x.end>now)).sort((a,b)=>b.at-a.at).slice(0,60)){
    try{const {from,until,...more}=F.details(await get(x.url),x.key.slice(0,10));Object.assign(x,more,{read:4});delete x.raw;if(from<until){x.start??=from;x.end??=until}}catch{}
    await wait(500);
   }
   return rows;
  }),
  // Minutes between checks. The FAA pages change by the minute. The rest publish more slowly.
  ...[['nas',3,F.nas],['hazards',10,F.rss],['storms',30,F.rss],['policy',15,F.rss],['transport',60,F.rss],['world',9,F.rss],['shipping',15,F.rss],['fed',9,F.fed],['fedrules',30,F.fed],['register',120,s=>F.register(JSON.parse(s))],['transits',360,F.transits]].map(([k,p,f])=>task(k,p*min,async s=>{const b=await get(F.feeds[k],s);return b==null?null:f(b)})),
  // Macro sources, each no more often than it publishes.
  ...(delete state.sources.smm,Object.entries(sources)).map(([k,x])=>task(k,x.every*min,async s=>{const b=await get(x.url,s);s.macro={role:x.role,from:x.from,home:x.home,size:x.size};if(b!=null)s.raw=(b.match(/<item\b/g)||[]).length;return b==null?null:x.read(b,s,now)})),
  task('bea',bea.every*min,async s=>{const b=await get(bea.url,s);return b==null?null:bea.read(b)}),
  (async()=>{for(const c of Object.keys(F.series)){await task(c,120*min,async s=>{const b=await get(F.oilURL(c),s);return b==null?null:F.oil(b,c)});if(state.sources[c].fetched>=now)await wait(700)}})()
 ]);
 const titles=['world','shipping','shanghai','antara','brasil','astana'].flatMap(k=>state.sources[k]?.value||[]).map(x=>x.title);
 const heard=[];if(gdeltDue(state.sources.gdelt,now))await task('gdelt',min,s=>gdelt(s,download,titles,now,r=>heard.push(...r)));
 if(heard.length){saveNews(dir,heard,now);console.log('News index: '+heard.length+' headlines read, '+(state.sources.gdelt.todo?.length||0)+' older files to go')}
 {const undated=(state.sources.gdelt?.value||[]).filter(x=>x.dated!==2);if(undated.length){const rows=loadNews(dir,now-4*864e5,now);for(const x of undated){if(x.dated&&!x.since)x.at=rows.find(r=>r.url===x.url)?.at??x.at;if(!x.since)x.at=firstReport(x,rows);x.dated=2}}}
 const prices=load('prices.json',{}),book=load('paper.json',null);if(book?.start)prices.keep=new Date(book.start-400*864e5).toISOString().slice(0,10);
 const priced=await refresh(prices,get,now);store('prices.json',prices);if(priced.length)console.log('Prices: '+priced.join(', '));
 const view=compile(state,Date.now()),fresh=newReleases(state,view.facts).map(f=>({...f,...locate(f,state.sources.hazards?.value)}));
 // Everything in force right now, for the map.
 // Keep what a replaced notice said, so the change can be stated from the source.
 const notices=new Map((state.sources.faa?.value||[]).map(x=>['FAA-'+x.key,x]));
 for(const f of view.facts){const p=notices.get(f.replaces);if(p)f.was={num:p.num,ends:p.end,title:p.title,basis:f.basis||'stated'}}
 const current={at:Date.now(),items:candidates(view.facts).filter(f=>!f.stale&&!['superseded','cancelled'].includes(f.status)&&!skip.has(f.role)).map(f=>({id:f.id,track:owner(f,track.get(f.role)),role:f.role,title:f.title,remarks:f.remarks||f.description||'',status:f.status,replaces:f.replaces,was:f.was,priority:f.priority,releasedAt:f.at,ends:f.end,url:f.url,...(f.since?{since:f.since}:{}),...(f.homeSize!=null?{homeSize:f.homeSize}:{}),...(notices.get(f.id)?.flow?{flow:notices.get(f.id).flow}:{}),...locate(f,state.sources.hazards?.value)})).filter(r=>eligible(r))};
 store('current.json',current);
 queue=activeRows(current,[...fresh,...queue]);store('queue.json',queue);store('state.json',state);
 const health=Object.fromEntries(Object.entries(state.sources).map(([k,s])=>[k,{fetched:s.fetched,error:s.error,items:Array.isArray(s.value)?s.value.length:s.value?1:0,...(s.raw?{listed:s.raw}:{})}]));store('health.json',{at:Date.now(),health});
 for(const [k,h] of Object.entries(health))console.log((h.error?'FAIL ':'ok   ')+k+' '+(h.error||h.items+' items'));
 console.log(asked+' requests, '+saved+' answered "unchanged"');
 console.log(fresh.length+' new releases, '+queue.length+' waiting for review');
}
if(process.argv[1]===new URL(import.meta.url).pathname)await main(process.argv[2]||'data');
