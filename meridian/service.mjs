// Meridian local collector. No API credentials or paid services.
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import * as F from './feeds.mjs';
import {randomBytes,timingSafeEqual} from 'node:crypto';
import {compile,recent,cleanTrack,trackId} from './reviewer.mjs';
import {runAgents,budget} from './agents.mjs';
import {provider,labels} from './providers.mjs';
import {observe,hypothesize,alertsFor} from './track.mjs';
const minute=60000, hour=60*minute;
const wait=ms=>new Promise(r=>setTimeout(r,ms));
async function download(url){
 const r=await fetch(url,{signal:AbortSignal.timeout(35000),headers:{'User-Agent':'MeridianPersonal/1.0','Accept-Encoding':'gzip',...(url.includes('digitraffic.fi')?{'Digitraffic-User':'MeridianPersonal/1.0'}:{})}});
 if(!r.ok)throw Error('HTTP '+r.status);
 const body=await r.text();
 if(body.length>25e6)throw Error('Size limit');
 return body;
}
export function createDesk({dashboard=false,dir=process.env.MERIDIAN_DATA||path.join(os.homedir(),'.meridian-local'),enabled=true,phone=false}={}){
 fs.mkdirSync(dir,{recursive:true,mode:0o700});
 const filename=path.join(dir,'history.json');
 const state=fs.existsSync(filename)?JSON.parse(fs.readFileSync(filename,'utf8')):{sources:{},history:{},reports:[],watch:{},alerts:[],seen:[]};
 const sources=state.sources,timers=[],busy=new Set();
 let stage='';
 let stopped=false,reviewing=false,model='',dirty=false;
 const save=()=>{
  if(!dirty)return;
  try{fs.writeFileSync(filename+'.tmp',JSON.stringify(state),{mode:0o600});fs.renameSync(filename+'.tmp',filename);dirty=false}
  catch(e){console.error('History unavailable:',e.message)}
 };
 const schedule=(fn,ms)=>{const timer=setInterval(fn,ms);timers.push(timer)};
 async function task(k,period,url,loader){
  const source=sources[k]??={};
  if(stopped||busy.has(k)||Date.now()<(source.next||0))return;
  busy.add(k);source.period=period;source.url=url;source.attempt=Date.now();
  try{
   const value=await loader();
   const now=Date.now();
   Object.assign(source,{value,fetched:now,error:null,failures:0,next:now+period});
   if(k.startsWith('air')||k==='ships'){
    const entries=state.history[k]??=[];
    entries.push({at:now,count:value.filter(x=>recent(x.at,now,k==='ships'?15*minute:3*minute)).length});
    state.history[k]=entries.filter(x=>now-x.at<24*hour).slice(-1500);
    for(const row of value){
     if(!recent(row.at,now,k==='ships'?15*minute:3*minute))continue;
     const trail=state.watch[row.id]??=[];
     if(!trail.length||trail.at(-1)[2]<row.at)trail.push([row.lat,row.lon,row.at]);
     if(trail.length>30)trail.shift();
    }
   }
   console.log(k,Array.isArray(value)?value.length:value?.day||'ok');
  }catch(e){
   source.error=String(e.message).slice(0,130);source.failures=(source.failures||0)+1;
   source.next=Date.now()+Math.min(30*minute,minute*2**(source.failures-1));console.warn(k,source.error);
  }finally{busy.delete(k);dirty=true}
 }
 const collect=async()=>{
  const now=Date.now(),day=F.dateKey(now);
  const url=F.listURL(day);
  void task('faa',2*minute,url,async()=>{
   const old=sources.faa.value||[],prior=new Map(old.map(x=>[x.key,x]));
   const entries=F.advisories(await download(url),day);
   if(!old.length||!old.some(x=>x.key.startsWith(F.dateKey(now-86400000)))){
    const last=F.dateKey(now-86400000);
    try{entries.push(...F.advisories(await download(F.listURL(last)),last).filter(x=>x.end>now))}catch{console.warn('Previous FAA day unavailable')}
   }
   for(const x of old)if(x.end>now&&!x.key.startsWith(day)&&!entries.some(t=>t.key===x.key))entries.push(x);
   for(const x of entries)if(prior.get(x.key)?.title===x.title)for(const k of ['remarks','reason','extension','changes','start','end','retry'])x[k]??=prior.get(x.key)[k];
   return entries;
  });
  void task('ships',minute,F.feeds.ships,async()=>{
   if(!sources.metadata?.fetched||Date.now()-sources.metadata.fetched>hour)
    await task('metadata',hour,F.feeds.metadata,async()=>JSON.parse(await download(F.feeds.metadata)));
   return F.ships(JSON.parse(await download(F.feeds.ships)),sources.metadata?.value);
  });
  for(const [k,period,parser] of [
   ['transits',6*hour,F.transits],['nas',2*minute,F.nas],['register',hour,s=>F.register(JSON.parse(s))],
   ['policy',10*minute,F.rss],['transport',15*minute,F.rss],['hazards',5*minute,F.rss],['storms',5*minute,F.rss],['shipping',15*minute,F.rss],['world',10*minute,F.rss]
  ])void task(k,period,F.feeds[k],async()=>parser(await download(F.feeds[k])));
  for(const code of Object.keys(F.series)){
   if(stopped)return;
   const url=F.oilURL(code);
   void task(code,[3,4,5].includes(new Date().getUTCDay())&&[14,15,16,17].includes(new Date().getUTCHours())?5*minute:hour,url,async()=>F.oil(await download(url),code));
   await wait(650);
  }
 };
 let index=0;
 const air=()=>{
  const keys=Object.keys(F.areas),area=keys[index++%keys.length],url=F.airURL(area);
  void task('air'+area,55000,url,async()=>F.flights(JSON.parse(await download(url)),area));
 };
 const details=async()=>{
  if(busy.has('details')||busy.has('faa'))return;
  const row=sources.faa?.value?.filter(x=>x.remarks===undefined&&/FCA RQD|ROUTE RQD|ROUTE RMD|ROUTE ADVISORY|ROUTE REQUIRED|CLOSURE|GROUND STOP|GROUND DELAY|AIRSPACE FLOW|ARRIVAL DELAYS|CNX|CANCEL/i.test(x.title)&&(!x.end||x.end>Date.now())&&(!x.retry||x.retry<Date.now())).sort((a,b)=>Number(/FCA RQD/i.test(b.title))-Number(/FCA RQD/i.test(a.title))||b.at-a.at)[0];
  if(!row)return;
  busy.add('details');
  try{const html=await download(row.url);if(!/<pre/i.test(html))throw Error('Bad detail');const {from,until,...more}=F.details(html,row.key.slice(0,10));Object.assign(row,more,{retry:0});if(from<until){row.start??=from;row.end??=until}}
  catch{row.retry=Date.now()+10*minute}
  finally{busy.delete('details');dirty=true}
 };
 const checkModel=async()=>{
  try{
   const r=await fetch('http://127.0.0.1:11434/api/tags',{signal:AbortSignal.timeout(2000)});
   const models=(await r.json()).models.map(x=>x.name).filter(x=>!/(cloud|embed|vision)/i.test(x));
   model=models.find(x=>x===process.env.MERIDIAN_MODEL)||(!process.env.MERIDIAN_MODEL&&models[0])||'';
  }catch{model=''}
 };
 // Claude first, then GPT, then a local model. A choice made in the app is kept.
 const make=id=>provider(id,{ollamaModel:model});
 const chosen=()=>{
  const want=state.provider||process.env.MERIDIAN_AI||(process.env.MERIDIAN_MODEL==='off'?'off':'');
  if(Object.hasOwn(labels,want))return make(want);
  return ['claude','gpt','ollama'].map(make).find(p=>p.ready)||make('off');
 };
 const limit=Math.max(0,Number(process.env.MERIDIAN_MAX_CALLS??80)||0);
 async function push(list){
  const topic=process.env.MERIDIAN_NTFY;if(!/^[\w-]{12,64}$/.test(topic||''))return;
  for(const a of list.slice(0,3))try{await fetch('https://ntfy.sh/',{method:'POST',signal:AbortSignal.timeout(10000),body:JSON.stringify({topic,title:'Meridian: '+a.change+', '+a.role,message:a.title.slice(0,300),priority:a.priority>=3?4:3,...(a.url?{click:a.url}:{})})})}catch{console.warn('Push failed')}
 }
 async function cycle(){
  if(reviewing||stopped)return;
  reviewing=true;
  try{
   await checkModel();
   const view=compile(state);if(!view.facts.length)return;
   const report=await runAgents((observe(state,view.facts),view),{previous:state.reports[0],ai:chosen(),hypotheses:hypothesize(state,view),usage:budget(state,limit,view.at),onStage:s=>{stage=s}});
   state.reports.unshift(report);state.reports.length=Math.min(state.reports.length,96);dirty=true;save();
  }catch(e){console.error(e.message)}finally{reviewing=false;stage=''}
 }
 function pulse(){
  const view=compile(state),now=Date.now();
  observe(state,view.facts,now);
  const fresh=alertsFor(state,view.facts,now);
  if(fresh.length){void push(fresh);state.alerts.unshift(...fresh.reverse());dirty=true}
  state.alerts=state.alerts.slice(0,120);
  for(const [id,trail] of Object.entries(state.watch))if(!trail.length||now-trail.at(-1)[2]>hour)delete state.watch[id];
  save();
 }
 if(enabled){
  void collect();air();void checkModel();
  schedule(collect,15000);schedule(air,5000);schedule(details,3200);schedule(pulse,15000);
  schedule(cycle,15*minute);timers.push(setTimeout(cycle,65000));
 }
 // Phone access. Anything that is not this computer needs the pairing key.
 const keyFile=path.join(dir,'phone-key');
 let key=phone&&fs.existsSync(keyFile)?fs.readFileSync(keyFile,'utf8').trim():'';
 if(phone&&!/^[\w-]{32}$/.test(key)){key=randomBytes(24).toString('base64url');fs.writeFileSync(keyFile,key,{mode:0o600})}
 const same=x=>!!key&&typeof x==='string'&&x.length===key.length&&timingSafeEqual(Buffer.from(x.padEnd(key.length).slice(0,key.length),'latin1'),Buffer.from(key,'latin1'));
 const local=/^(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$/;
 const lan=/^(10\.\d+\.\d+\.\d+|192\.168\.\d+\.\d+|172\.(1[6-9]|2\d|3[01])\.\d+\.\d+|100\.\d+\.\d+\.\d+|[\w-]+\.local|[\w-]+\.[\w-]+\.ts\.net)(:\d+)?$/i;
 const readBody=async req=>{let b='';for await(const c of req){b+=c;if(b.length>2000)throw Error('Too large')}return JSON.parse(b||'{}')};
 const files={'/desk/':['index.html','text/html'],'/desk/map.json':['../public/data/countries.geojson','application/json'],'/desk/mark.svg':['mark.svg','image/svg+xml'],'/desk/app.js':['app.js','text/javascript'],'/desk/style.css':['style.css','text/css'],'/desk/phone/':['phone/index.html','text/html'],'/desk/phone/app.js':['phone/app.js','text/javascript'],'/desk/phone/style.css':['phone/style.css','text/css'],'/desk/phone/sw.js':['phone/sw.js','text/javascript'],
  '/desk/phone/icon-180.png':['phone/icon-180.png','image/png'],'/desk/phone/icon-192.png':['phone/icon-192.png','image/png'],'/desk/phone/icon-512.png':['phone/icon-512.png','image/png'],'/desk/license':['../LICENSE','text/plain']};
 async function handle(req,res){
  res.setHeader('Cache-Control','no-store');res.setHeader('X-Content-Type-Options','nosniff');
  res.setHeader('Content-Security-Policy',"default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'self'; base-uri 'none'; object-src 'none'");
  const send=(code,data,type='application/json')=>{res.writeHead(code,{'Content-Type':type+'; charset=utf-8'});res.end(type==='application/json'&&!Buffer.isBuffer(data)?JSON.stringify(data):data)};
  try{
   const u=new URL(req.url,'http://localhost'),p=u.pathname;
   const host=req.headers.host||'',here=local.test(host)&&/^(::1|(::ffff:)?127\.)/.test(req.socket?.remoteAddress||'');
   if(!here){
    if(!phone||!lan.test(host))return send(403,{error:'This computer only. Start with --phone to allow a paired phone.'});
    if(p==='/desk/pair'&&same(u.searchParams.get('k'))){
     res.setHeader('Set-Cookie','meridian='+key+'; Path=/desk; HttpOnly; SameSite=Strict; Max-Age=31536000'+(host.includes('.ts.net')?'; Secure':''));
     res.setHeader('Referrer-Policy','no-referrer');res.writeHead(302,{Location:'/desk/phone/'});return res.end();
    }
    if(!same(/(?:^|;\s*)meridian=([\w-]+)/.exec(req.headers.cookie||'')?.[1]))return send(401,'Open the pairing link shown on the computer running Meridian.','text/plain');
   }
   if(p==='/desk/phone/manifest.json')return send(200,{name:'Meridian',short_name:'Meridian',id:'/desk/phone/',start_url:here?'/desk/phone/':'/desk/pair?k='+key,scope:'/desk/',display:'standalone',background_color:'#09131b',theme_color:'#09131b',icons:[192,512].map(n=>({src:'icon-'+n+'.png',sizes:n+'x'+n,type:'image/png'}))});
   const trusted=req.method==='POST'&&['http://'+host,'https://'+host].includes(req.headers.origin)&&!!req.headers['x-meridian'];
   if(p==='/desk/review'&&trusted){
    if(!reviewing&&Date.now()-(state.reports[0]?.at||0)>10000)void cycle();
    return send(202,{reviewing});
   }
   if(p==='/desk/provider'&&trusted){
    const {id}=await readBody(req);if(!Object.hasOwn(labels,id))return send(400,{error:'Unknown provider'});
    await checkModel();const x=make(id);if(!x.ready)return send(409,{error:x.why});
    state.provider=id;dirty=true;save();return send(200,{id});
   }
   if(p==='/desk/track'&&trusted){
    const {name,remove}=await readBody(req),list=state.tracks??=[];
    if(remove){state.tracks=list.filter(n=>trackId(n)!==remove);dirty=true;save();return send(200,state.tracks)}
    const n=cleanTrack(name);
    if(n.length<3)return send(400,{error:'Use at least 3 letters or numbers'});
    if(list.length>=8)return send(400,{error:'Limit is 8 of your own. Remove one first.'});
    if(!list.some(x=>trackId(x)===trackId(n)))list.push(n);
    dirty=true;save();return send(200,list);
   }
   if(req.method!=='GET')return send(405,{});
   if(Object.hasOwn(files,p)){
    const [name,type]=files[p];return send(200,fs.readFileSync(path.join(process.cwd(),'meridian',name)),type);
   }
   if(p==='/desk/history')return send(200,state.reports);
   if(p==='/desk/trail')return send(200,Object.hasOwn(state.watch,u.searchParams.get('id'))?state.watch[u.searchParams.get('id')]:[]);
   if(p==='/desk/versions')return send(200,Object.hasOwn(state.versions||{},u.searchParams.get('id'))?state.versions[u.searchParams.get('id')].rows:[]);
   if(p==='/desk/data'||p==='/desk/context'){
    const v=compile(state);observe(state,v.facts);
    const hypotheses=Object.entries(state.hypotheses||{}).map(([key,h])=>({key,...h})).sort((a,b)=>b.last-a.last||b.first-a.first);
    const health=Object.fromEntries(Object.entries(sources).map(([k,{value,...s}])=>[k,{...s,fetching:busy.has(k)}]));
    const base={at:v.at,links:v.links,managers:v.managers,facts:v.facts,health,hypotheses,report:state.reports[0],reviewing,stage,model:labels[chosen().id]+(chosen().ready?'':' (not ready)'),ai:{id:chosen().id,ready:chosen().ready,limit,calls:state.usage?.day===new Date().toISOString().slice(0,10)?state.usage.calls:0,push:/^[\w-]{12,64}$/.test(process.env.MERIDIAN_NTFY||''),options:Object.keys(labels).map(id=>{const x=make(id);return {id,label:labels[id],ready:x.ready,via:x.via,why:x.why,lead:x.ready&&!x.off?x.name('lead'):'',manager:x.ready&&!x.off?x.name('manager'):''}})},dashboard};
    if(p==='/desk/context')return send(200,base);
    return send(200,{...base,ships:v.ships,aircraft:v.aircraft,alerts:state.alerts,transits:sources.transits?.value||[],oils:Object.keys(F.series).map(k=>sources[k]?.value).filter(Boolean)});
   }
   return send(404,{});
  }catch(e){return send(e instanceof SyntaxError||e.message==='Too large'?400:500,{error:e.message})}
 }
 return {handle,key,close(){stopped=true;timers.forEach(clearInterval);save()}};
}
