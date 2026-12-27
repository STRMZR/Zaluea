// GDELT's 15-minute world news files, cut down to transport and energy stories that several outlets wrote up separately. AGPL-3.0-only.
// Data: The GDELT Project, https://www.gdeltproject.org/
import {inflateRawSync} from 'node:zlib';
import {macroRole,outletsNeeded} from './macro.mjs';
import {backlog,keep as worthKeeping} from './news.mjs';
import {voice} from './voices.mjs';
const min=60000,base='https://data.gdeltproject.org/gdeltv2/';
export const stampTime=s=>Date.UTC(+s.slice(0,4),s.slice(4,6)-1,+s.slice(6,8),+s.slice(8,10),+s.slice(10,12)),timeStamp=t=>new Date(t).toISOString().replace(/\D/g,'').slice(0,14);
const kinds=[
 ['Shipping coverage',/\b(?:oil tankers?|tankers?|cargo ships?|container ships?|bulk carriers?|merchant (?:ships?|vessels?)|commercial (?:ships?|vessels?)|vessels?|shipping|seafarers?|ports?|strait|canal|red sea|hormuz)\b/i],
 ['Energy coverage',/\b(?:refiner(?:y|ies)|pipelines?|crude|opec\+?|lng|oil ?fields?|oil (?:exports?|output|production|supply|terminal|facility|facilities|depot|rig)|natural gas|gas (?:field|exports?|supply|terminal)|power grid|strategic petroleum)\b/i],
 ['Aviation coverage',/\b(?:airspace|airports?|airlines?|flights|air traffic)\b/i]];
const event=/\b(?:attack\w*|struck|strikes?|hit by|missiles?|drones?|seiz\w+|hijack\w*|collid\w+|collision|sank|sinks?|sinking|capsiz\w+|aground|explo\w+|fires?|blaze|clos(?:ed|es|ure|ing)|shut\w*|halt\w*|suspend\w*|block\w*|sanction\w*|embargo\w*|outages?|disrupt\w*|divert\w*|reroute\w*|evacuat\w*|spill\w*|leak\w*|cancel\w*|ground(?:ed|s) flights|stranded|cuts? (?:output|production)|raises? output|output (?:cut|hike)|reopen\w*|resum\w*|force majeure|violat\w+)\b/i;
// Local accidents, opinion, sport, company promotion and price commentary.
const noise=/\b(?:tanker truck|fuel truck|lorry|highway|motorway|water tanker|milk|trucker|drug|cocaine|marijuana|smuggl\w*|arrest\w*|robbe\w*|lawsuit|recipe|review|podcast|opinion|editorial|explainer|quiz|horoscope|price target|stocks? to (?:buy|watch)|dividend|earnings|shares? of|nyse|nasdaq|analysts?|market size|forecast 20\d\d|webinar|awards?|wins? contract|partnership|celebrat\w*|anniversary|movie|film|game|football|cricket|airport road|port st|passport|usb|sports?|horror|passenger (?:arrested|kicked)|unruly|baggage|tsa|ww3|world war|fury|furious|fears? soar\w*|slams?|shock(?:ing|er)?|horrif\w*|terrif\w*|chief's corner|partner to)\b/i;
const known=['reuters.com','apnews.com','bloomberg.com','ft.com','wsj.com','aljazeera.com','cnbc.com','theguardian.com','nytimes.com','washingtonpost.com','cnn.com','dw.com','france24.com','lloydslist.com','gcaptain.com','splash247.com','tradewindsnews.com','hellenicshippingnews.com','seatrade-maritime.com','oilprice.com','rigzone.com','spglobal.com','upstreamonline.com','argusmedia.com','offshore-energy.biz','simpleflying.com','flightglobal.com','aviationweek.com','japantimes.co.jp','straitstimes.com','scmp.com','koreaherald.com','thenationalnews.com','timesofisrael.com','abc.net.au','cbc.ca','npr.org','cbsnews.com','nbcnews.com','abcnews.go.com','axios.com','politico.com'];
const ent={amp:'&',quot:'"',apos:"'",lt:'<',gt:'>',nbsp:' '},decode=s=>s.replace(/&#(x?)([\da-f]+);/gi,(m,x,n)=>{const c=parseInt(n,x?16:10);return c>31&&c<0x110000?String.fromCodePoint(c):' '}).replace(/&(\w+);/g,(m,n)=>ent[n]??' ');
export const tidy=s=>decode(decode(s)).replace(/\s*[-–—|]\s*(?:Xinhua|Reuters|AP|AFP|Bloomberg)\s*$/i,'').replace(/\s+/g,' ').replace(/\s+[|–—•·-]\s+[^|–—•·]{2,45}$/,'').replace(/\s+[|•·]\s+.*$/,'').trim();
const stop=new Set('the and for are with from that this has have was were will its into after over amid says said new more than near off about against their they his her out who why how what when where could may but not all one two three first off'.split(' '));
const stem=w=>w.length>5?w.replace(/(?:ing|ed|es|s)$/,''):w.replace(/s$/,''),words=t=>new Set((t.toLowerCase().normalize('NFKD').match(/[a-z0-9]{3,}/g)||[]).filter(w=>!stop.has(w)).map(stem));
export function alike(a,b){const x=words(a),y=words(b);let n=0;for(const w of x)if(y.has(w))n++;return n>=3&&n/Math.min(x.size,y.size)>=.5}
// Near-identical headlines are treated as one original, so only clearly different wording counts as a second report.
const same=(a,b)=>{const x=words(a),y=words(b);let n=0;for(const w of x)if(y.has(w))n++;return n/(x.size+y.size-n||1)>=.65};
const plainTitle=t=>[...words(t)].sort().join(' ');
const site=d=>{const p=String(d).toLowerCase().replace(/^www\./,'').split('.');return p.slice(-(p.length>2&&p.at(-2).length<=3?3:2)).join('.')};
export function classify(t){if(t.length<25||t.length>240)return null;if(voice(t))return 'Leader statements';if(noise.test(t))return null;return event.test(t)&&kinds.find(([,re])=>re.test(t))?.[0]||macroRole(t)}
// One zip entry -> article rows that pass the topic filter.
export function readFile(buf,at){
 if(buf.readUInt32LE(0)!==0x04034b50)throw Error('Unexpected GDELT file');
 const start=30+buf.readUInt16LE(26)+buf.readUInt16LE(28),raw=inflateRawSync(buf.subarray(start),{maxOutputLength:2e8}).toString('utf8'),out=[],index=[];let total=0;
 for(const line of raw.split('\n')){
  const c=line.split('\t');if(c[2]!=='1'||!/^https?:\/\//.test(c[4]||''))continue;total++;
  const t=tidy(line.match(/<PAGE_TITLE>(.*?)<\/PAGE_TITLE>/)?.[1]||''),role=t&&classify(t);
  if(role)out.push({t,d:site(c[3]),u:c[4].slice(0,400),at,role});if(t&&worthKeeping(t))index.push({t,d:site(c[3]),u:c[4].slice(0,400),at});
 }
 if(!total)throw Error('Empty GDELT file');return {rows:out,index,total};
}
// A story counts when at least two outlets wrote their own headline. The same headline on many sites is one copy.
export function stories(pool,old=[],covered=[],now=Date.now(),perDay=44,perRun=6,perRole=6){
 const out=old.filter(s=>now-s.at<3*864e5&&classify(s.title)===s.role),groups=[];
 for(const r of [...pool].sort((a,b)=>a.at-b.at)){const g=groups.find(g=>g.role===r.role&&g.rows.some(x=>alike(x.t,r.t)));g?g.rows.push(r):groups.push({role:r.role,rows:[r]})}
 const fresh=[];
 for(const g of groups){
  const byWording=new Map();for(const r of g.rows)if(!byWording.has(plainTitle(r.t)))byWording.set(plainTitle(r.t),r);
  const own=[];for(const r of byWording.values())if(!own.some(o=>o.d===r.d||same(o.t,r.t)))own.push(r);
  const sites=[...new Set(g.rows.map(r=>r.d))];
  if(own.length<(outletsNeeded[g.role]||2)||covered.some(t=>g.rows.some(r=>alike(t,r.t)))||out.some(s=>g.rows.some(r=>alike(s.title,r.t))))continue;
  const best=[...g.rows].sort((a,b)=>(known.includes(b.d)-known.includes(a.d))||a.at-b.at)[0];
  fresh.push({title:best.t,url:best.u,at:g.rows[0].at,role:g.role,outlets:own.length,sites:sites.sort((a,b)=>known.includes(b)-known.includes(a)).slice(0,5),count:sites.length});
 }
 const room=Math.min(perRun,perDay-out.filter(s=>now-s.at<864e5).length);
 // Each subject has its own daily share, so one war or one market cannot crowd out the rest.
 const used={};for(const s of out)if(now-s.at<864e5)used[s.role]=(used[s.role]||0)+1;
 return [...out,...fresh.sort((a,b)=>b.outlets-a.outlets||b.count-a.count).filter(s=>(used[s.role]=(used[s.role]||0)+1)<=perRole).slice(0,Math.max(0,room))].sort((a,b)=>b.at-a.at);
}
// Files are named by the clock, every 15 minutes. A new one can be missing for up to an hour, so it is tried again every 12 minutes for 2 hours, then skipped.
export function gdeltFiles(s,now=Date.now()){
 const newest=Math.floor((now-5*min)/(15*min))*15*min,done=new Set(s?.done||[]),tried=s?.tried||{},out=[];
 for(let t=newest-(s?.from?7:3)*15*min;t<=newest;t+=15*min){const k=timeStamp(t);if(!(s?.from>k)&&!done.has(k)&&!(now-tried[k]<11.5*min))out.push(k)}
 return out.slice(-4);
}
export const gdeltDue=(s,now=Date.now())=>gdeltFiles(s,now).length>0||!s?.todo||s.todo.length>0;
export async function gdelt(s,download,covered,now=Date.now(),store=()=>{}){
 const files=gdeltFiles(s,now),done=new Set(s.done||[]),tried=Object.fromEntries(Object.entries(s.tried||{}).filter(([k])=>now-stampTime(k)<3*60*min));
 s.from??=files[0];
 let pool=(s.pool||[]).filter(r=>now-r.at<12*60*min&&classify(r.t)===r.role),bad='';
 for(const k of files){tried[k]=now;try{const f=readFile(await download(base+k+'.gkg.csv.zip'),stampTime(k));pool.push(...f.rows);store(f.index);s.read=f.total;done.add(k);s.latest=now}catch(e){if(!/HTTP 404/.test(e.message))bad=(e.cause?.code||e.message)+' for '+k}}
 // Four older files a run until the past week is covered. A missing one is skipped.
 for(const k of backlog(s,now).splice(0,4))try{store(readFile(await download(base+k+'.gkg.csv.zip'),stampTime(k)).index)}catch{}
 s.done=[...done].sort().slice(-14);s.tried=tried;s.pool=pool.sort((a,b)=>a.at-b.at).slice(-3000);
 const out=stories(s.pool,s.value||[],covered,now);
 if(bad)throw Error(bad);if(s.latest?now-s.latest>2*60*min:Object.keys(tried).length>=8)throw Error('No new GDELT file for 2 hours');
 return out;
}
