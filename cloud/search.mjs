// The lead sends managers to search the web: to find out why something happened, and to check how widely a major event is reported. AGPL-3.0-only.
import fs from 'node:fs';
import {articles,newsURL,overlap} from '../hosted/web.mjs';
import {allowed,sentences,story} from './read.mjs';
import {book} from './market.mjs';
import {named} from './world.mjs';
import {tidy} from './gdelt.mjs';
const hour=36e5,day=24*hour,agent='MeridianPersonal/1.0';
const subject={'prices:oil':['"oil prices"','oil|crude|brent'],'prices:PROPANE':['"propane prices"','propane'],'prices:NATGAS':['"natural gas prices"','natural gas|gas price'],'prices:METALS':['("copper prices" OR "metal prices" OR "iron ore prices")','copper|metal|iron ore'],'prices:FOOD':['("wheat prices" OR "corn prices" OR "grain prices" OR "soybean prices")','wheat|corn|grain|soy'],'prices:WOOD':['"lumber prices"','lumber'],'prices:TREASURY':['"Treasury yields"','treasur|yields'],'prices:USD':['"US dollar"','dollar']};
// What to ask, and which words a useful headline must contain.
export function question(p,now=Date.now()){
 if(p.kind==='airports'){const place=p.id.slice(9).replace(/^the /,'').replace(/ (?:area|ski country)$/,'');return {q:'"'+place+'" (airport OR airports OR flights) (delays OR delayed OR disruption)',must:'airport|flight|travel|faa|airline',from:now-2*day,to:now}}
 if(p.kind!=='prices')return null;const k=p.id.slice(7),name=book[k]?.name,[q,must]=subject[p.id]||(name?['"'+name+'"',name.split(' ').at(-1).toLowerCase()]:[]);if(!q)return null;
 const end=Date.parse((p.asof||new Date(now).toISOString().slice(0,10))+'T23:59:00Z'),up=!/fell/.test(p.title);
 // Only the week of the move and the day after it, so the search cannot blame something that came later.
 return {q:q+' '+(up?'(rise OR surge OR jump OR climb OR gain)':'(fall OR drop OR slide OR tumble OR slump)'),must,from:end-8*day,to:Math.min(now,end+day),up};
}
const reasons=[['Threat to Middle East supply or shipping',/\b(?:iran|houthi|hormuz|red sea|yemen|israel|gulf|middle east|tankers?|geopolit\w+|attacks?|supply (?:risks?|fears|concerns|threats?))\b/i],['A decision by oil producers or sanctions',/\b(?:opec\+?|sanctions?|output (?:cuts?|deal)|production cuts?|embargo|quotas?)\b/i],['Low US stocks',/\b(?:inventor(?:y|ies)|stockpiles?|stocks? (?:draw|fall|drop)|draws?)\b/i],['A weaker dollar',/\b(?:weaker|softer|falling) dollar\b/i],['A broad move in the dollar',/\bdollar\b/i],['Cold weather raising heating demand',/\b(?:cold|freez\w+|winter|arctic|heating)\b/i],['Colder weather',/\b(?:cold|freez\w+|winter|arctic|heating)\b/i],['Milder weather',/\b(?:mild|warm\w*)\b/i],['Strong demand for fuel',/\bdemand\b/i],['Local pipeline or storage trouble',/\b(?:pipelines?|storage|outage|export terminal)\b/i],['Pulled along by crude oil',/\b(?:crude|oil)\b/i],
 ['Holiday travel peak',/\b(?:holiday|christmas|new year|thanksgiving|record (?:travel|crowds)|busiest|peak travel)\b/i],['Weather at the airports',/\b(?:fog|thunderstorms?|wind|snow|ice|weather)\b/i],['Knock-on delays from a storm elsewhere',/\b(?:storm|blizzard)\b/i],['Short staffing',/\b(?:staff\w*|controllers?|shortages?)\b/i],['Outage, equipment or security problem',/\b(?:outage|equipment|radar|cyber\w*|security|evacuat\w*|computer)\b/i],['Fewer open routes',/\b(?:airspace (?:clos\w+|restrict\w+)|reroute\w*|military|rocket|launch)\b/i],
 ['The move in oil',/\b(?:oil|crude)\b/i],['News from the country itself',/\b(?:central bank|rates?|inflation|election|government|politic\w+|deficit|debt|intervention|president|minister|budget)\b/i],['Metal supply or demand news',/\b(?:mines?|smelters?|supply|china|demand|tariffs?|strike)\b/i],['Harvest or export news',/\b(?:harvest|crop|drought|rain|weather|export\w*|supply)\b/i],['News about the economy',/\b(?:fed|inflation|jobs|payrolls|growth|rates?|data)\b/i]];
const because=/\b(?:as|after|amid|due to|because of|following|over|on)\s+((?!monday|tuesday|wednesday|thursday|friday|saturday|sunday|track|course|the day|record highs?\b)[a-z0-9$'"“‘].{7,110})$/i;
// Headlines usually say why: "Oil jumps as tanker is seized". Only the part after "as", "after" or "amid" counts as a reason.
export function explain(found,p,must){
 const by={},re=new RegExp(must,'i'),names=new Set(p.causes.map(c=>c.name));let gave=0;
 for(const a of found){if(!re.test(a.title))continue;const why=a.title.match(because)?.[1];if(!why||/\b(?:may|might|could|analysts? say|what to know)\b/i.test(why))continue;const hit=reasons.find(([n,r])=>names.has(n)&&r.test(why)),k=hit?.[0]||'Another reason given in the press';gave++;(by[k]??=[]).push({title:tidy(a.title).slice(0,180),url:a.url,domain:a.domain,at:a.at})}
 const out=Object.entries(by).map(([cause,l])=>({cause,outlets:new Set(l.map(x=>x.domain)).size,top:l[0]})).sort((a,b)=>b.outlets-a.outlets);
 return {read:found.length,gave,causes:out.filter(x=>x.cause!=='Another reason given in the press'||x.outlets>=2).slice(0,5)};
}
export function confirm(found,title){const same=found.filter(a=>{const o=overlap(a.title,title);return o.n>=3&&o.share>=.4}),denial=found.find(a=>{const o=overlap(a.title,title);return o.n>=2&&/\b(?:den(?:y|ies|ied)|false (?:claim|report)|hoax|debunk\w*|refut\w+|no evidence)\b/i.test(a.title)&&!/\b(?:den(?:y|ies|ied)|refut\w+)\b/i.test(title)});return {outlets:new Set(same.map(a=>a.domain)).size,denial:denial?{title:tidy(denial.title).slice(0,180),url:denial.url,domain:denial.domain}:null}}
const eventQuery=t=>{const n=named(t).slice(0,2).map(x=>x.name).filter(x=>!/^(?:European Union|United States)$/.test(x)),drop=new Set(n.join(' ').toLowerCase().split(' ')),w=[...new Set((t.toLowerCase().match(/[a-z]{5,}/g)||[]).filter(x=>!drop.has(x)&&![...drop].some(d=>x.slice(0,5)===d.slice(0,5))&&!/^(?:after|before|against|warns?|potential|accuses|ahead|other|their|under|about|officials?|which|could|would)$/.test(x)))].slice(0,3-Math.min(1,n.length)+1);return [...n.map(x=>'"'+x+'"'),...w].slice(0,4).join(' ')};
// Two searches a run at most, and the same thing no more often than every few hours. The heaviest open question goes first.
export function plan(why,events,done={},now=Date.now(),max=2){
 const jobs=[];for(const p of why?.open||[]){const x=question(p,now);if(x)jobs.push({id:'why:'+p.id+(p.asof?':'+p.asof:''),kind:'why',p,...x,every:p.asof?12*hour:4*hour,s:p.impact+30})}
 for(const e of (events||[]).filter(e=>e.level==='Major'&&now-e.at<2*day&&!/^(?:Central bank|Official statements|Sanctions)/.test(e.role||'')))jobs.push({id:'ev:'+e.id,kind:'event',e,q:eventQuery(e.title),from:e.at-day,to:now,every:8*hour,s:e.score});
 return jobs.filter(j=>{const d=done[j.id];return !d||now-d.tried>(d.error?Math.min(4*hour,20*6e4*2**Math.min(4,d.fails||1)):j.every)}).sort((a,b)=>b.s-(done[b.id]?20:0)-a.s+(done[a.id]?20:0)).slice(0,max);
}
// Open one page the search found. The site's own rules decide, and publishers known to refuse or charge for automated reading are never opened.
const closed=/(?:^|\.)(?:bbc\.(?:co\.uk|com)|nytimes\.com|wsj\.com|ft\.com|bloomberg\.com|reuters\.com|washingtonpost\.com|economist\.com|theathletic\.com|barrons\.com|marketwatch\.com|businessinsider\.com|telegraph\.co\.uk|thetimes\.co\.uk|latimes\.com|cnn\.com|apnews\.com|theguardian\.com|cnbc\.com)$/i;
const get0=u=>fetch(u,{signal:AbortSignal.timeout(15000),headers:{'User-Agent':agent}});
export async function openPage(url,must,get=get0){
 const u=new URL(url);if(u.protocol!=='https:'||closed.test(u.hostname))return null;const r=await get(u.origin+'/robots.txt');if(!(r.status===404||r.ok)||!allowed(r.status===404?'':await r.text(),u.pathname+u.search))return null;
 const g=await get(url);if(!g.ok||g.headers?.get?.('tdm-reservation')==='1'||new URL(g.url||url).hostname.replace(/^www\./,'')!==u.hostname.replace(/^www\./,''))return null;const h=await g.text();if(h.length>5e6||/<meta[^>]+(?:tdm-reservation|noai)[^>]*>/i.test(h))return null;
 const re=new RegExp(must,'i'),all=sentences(story(h)),n=s=>s.split(/\s+/).length,q=all.find(s=>n(s)<=26&&re.test(s)&&/\b(?:because|due to|caused by|after|as|amid|driven by|on (?:fears|concerns))\b/i.test(s)&&(s.match(/["“”]/g)||[]).length%2===0);return q?{quote:q,domain:u.hostname.replace(/^www\./,'')}:null;
}
export async function run({why,events,old,now=Date.now(),get=get0,wait=ms=>new Promise(r=>setTimeout(r,ms))}){
 const done=Object.fromEntries(Object.entries(old?.done||{}).filter(([,d])=>now-d.tried<4*day)),log=[],jobs=plan(why,events,done,now);let first=true;
 for(const j of jobs){
  if(!first)await wait(7000);first=false;const was=done[j.id];
  try{
   let b;for(let i=0;i<2;i++){const r=await get(newsURL(j.q,j));b=await r.text();if(r.status!==429&&!/limit requests/i.test(b))break;if(!i)await wait(9000)}
   const found=articles(b),base={kind:j.kind,q:j.q,at:Date.now(),tried:now,fails:0,error:null};
   if(j.kind==='why'){const x=explain(found,j.p,j.must);for(const c of x.causes.slice(0,2)){try{const page=await openPage(c.top.url,j.must,get);if(page){c.quote=page;break}}catch{}}done[j.id]={...base,...x};log.push(j.p.title+': '+x.read+' articles, '+x.gave+' give a reason')}
   else{const x=confirm(found,j.e.title);done[j.id]={...base,read:found.length,...x};log.push(j.e.title.slice(0,60)+': '+x.outlets+' outlets'+(x.denial?', one denial':''))}
  }catch(e){done[j.id]={...(was||{kind:j.kind}),tried:now,fails:(was?.fails||0)+1,error:String(e.cause?.code||e.message).slice(0,120)};log.push('failed: '+done[j.id].error)}
 }
 return {out:{at:now,done},log};
}
if(process.argv[1]===new URL(import.meta.url).pathname){const dir=process.argv[2]||'data',load=(f,d)=>{try{return JSON.parse(fs.readFileSync(dir+'/'+f,'utf8'))}catch{return d}},{out,log}=await run({why:load('why.json',null),events:load('events.json',{}).events,old:load('search.json',null)});fs.writeFileSync(dir+'/search.json',JSON.stringify(out));console.log(log.length?'Searched the web. '+log.join(' | '):'Nothing new to search for.')}
