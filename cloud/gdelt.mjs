// GDELT's 15-minute world news files, cut down to transport and energy stories that several outlets wrote up separately. AGPL-3.0-only.
// Data: The GDELT Project, https://www.gdeltproject.org/
import {inflateRawSync} from 'node:zlib';
import {macroRole,outletsNeeded,weigh} from './macro.mjs';
import {backlog,keep as worthKeeping} from './news.mjs';
import {voice} from './voices.mjs';
import {assault,named,talkOfForce} from './world.mjs';
const min=60000,base='https://data.gdeltproject.org/gdeltv2/';
export const stampTime=s=>Date.UTC(+s.slice(0,4),s.slice(4,6)-1,+s.slice(6,8),+s.slice(8,10),+s.slice(10,12)),timeStamp=t=>new Date(t).toISOString().replace(/\D/g,'').slice(0,14);
const kinds=[
 ['Shipping coverage',/\b(?:oil tankers?|tankers?|cargo ships?|container ships?|bulk carriers?|merchant (?:ships?|vessels?)|commercial (?:ships?|vessels?)|vessels?|shipping|seafarers?|ports?|strait|canal|red sea|hormuz)\b/i],
 ['Energy coverage',/\b(?:refiner(?:y|ies)|pipelines?|crude|opec\+?|lng|oil ?fields?|oil (?:exports?|output|production|supply|terminal|facility|facilities|depot|rig)|natural gas|gas (?:field|exports?|supply|terminal)|power grid|strategic petroleum)\b/i],
 ['Aviation coverage',/\b(?:airspace|airports?|airlines?|flights|air traffic)\b/i]];
const event=/\b(?:attack\w*|struck|strikes?|hit by|missiles?|drones?|seiz\w+|hijack\w*|collid\w+|collision|sank|sinks?|sinking|capsiz\w+|aground|explo\w+|fires?|blaze|clos(?:ed|es|ure|ing)|shut\w*|halt\w*|suspend\w*|block\w*|sanction\w*|embargo\w*|outages?|disrupt\w*|divert\w*|reroute\w*|evacuat\w*|spill\w*|leak\w*|cancel\w*|ground(?:ed|s) flights|stranded|cuts? (?:output|production)|raises? output|output (?:cut|hike)|reopen\w*|resum\w*|force majeure|violat\w+)\b/i;
// Local accidents, opinion, sport, company promotion and price commentary.
const noise=/\b(?:tanker truck|fuel truck|lorry|highway|motorway|water tanker|milk|trucker|drug|cocaine|marijuana|smuggl\w*|arrest\w*|robbe\w*|lawsuit|recipe|review|podcast|opinion|editorial|explainer|quiz|horoscope|price target|stocks? to (?:buy|watch)|dividend|earnings|shares? of|nyse|nasdaq|analysts?|market size|forecast 20\d\d|webinar|awards?|wins? contract|partnership|celebrat\w*|anniversary|movie|film|game|football|cricket|airport road|port st|passport|usb|sports?|horror|passenger (?:arrested|kicked)|unruly|tells troops|baggage|tsa|ww3|world war|fury|furious|fears? soar\w*|slams?|shock(?:ing|er)?|horrif\w*|terrif\w*|chief's corner|partner to)\b/i;
const known=['reuters.com','apnews.com','bloomberg.com','ft.com','wsj.com','aljazeera.com','cnbc.com','theguardian.com','nytimes.com','washingtonpost.com','cnn.com','dw.com','france24.com','lloydslist.com','gcaptain.com','splash247.com','tradewindsnews.com','hellenicshippingnews.com','seatrade-maritime.com','oilprice.com','rigzone.com','spglobal.com','upstreamonline.com','argusmedia.com','offshore-energy.biz','simpleflying.com','flightglobal.com','aviationweek.com','japantimes.co.jp','straitstimes.com','scmp.com','koreaherald.com','thenationalnews.com','timesofisrael.com','abc.net.au','cbc.ca','npr.org','cbsnews.com','nbcnews.com','abcnews.go.com','axios.com','politico.com'];
const ent={amp:'&',quot:'"',apos:"'",lt:'<',gt:'>',nbsp:' '},decode=s=>s.replace(/&#(x?)([\da-f]+);/gi,(m,x,n)=>{const c=parseInt(n,x?16:10);return c>31&&c<0x110000?String.fromCodePoint(c):' '}).replace(/&(\w+);/g,(m,n)=>ent[n]??' ');
export const tidy=s=>decode(decode(s)).replace(/\s*[-–—|]\s*(?:Xinhua|Reuters|AP|AFP|Bloomberg)\s*$/i,'').replace(/\s+/g,' ').replace(/\s+[|–—•·-]\s+[^|–—•·]{2,45}$/,'').replace(/\s+[|•·]\s+.*$/,'').trim();
const stop=new Set('the and for are with from that this has have was were will its into after over amid says said new more than near off about against their they his her out who why how what when where could may but not all one two three first off'.split(' '));
const stem=w=>w.length>5?w.replace(/(?:ing|ed|es|s)$/,''):w.replace(/s$/,''),words=t=>new Set((t.toLowerCase().normalize('NFKD').match(/[a-z0-9]{3,}/g)||[]).filter(w=>!stop.has(w)).map(stem));
// Two headlines that name different places are different events, however alike the wording: a tanker hit off Saudi Arabia is not a tanker hit near Hormuz.
const next_=[['Strait of Hormuz','Iran','Oman','UAE'],['Red Sea','Houthis','Yemen','Saudi Arabia'],['Hezbollah','Lebanon','Israel'],['Hamas','Gaza','Israel'],['Black Sea','Ukraine','Russia'],['Baltic Sea','Finland','Poland','Russia']];
// A strike that has happened is a new story, never an update to the threats before it.
export function apart(a,b){if(assault(a)&&talkOfForce(b)||assault(b)&&talkOfForce(a))return true;const x=named(a).map(n=>n.name),y=named(b).map(n=>n.name);return x.length>0&&y.length>0&&!x.some(p=>y.includes(p)||next_.some(g=>g.includes(p)&&y.some(q=>g.includes(q))))}
export function alike(a,b){if(apart(a,b))return false;const x=words(a),y=words(b);let n=0;for(const w of x)if(y.has(w))n++;return n>=3&&n/Math.min(x.size,y.size)>=.5}
// Near-identical headlines are treated as one original, so only clearly different wording counts as a second report.
const same=(a,b)=>{const x=words(a),y=words(b);let n=0;for(const w of x)if(y.has(w))n++;return n/(x.size+y.size-n||1)>=.65};
const plainTitle=t=>[...words(t)].sort().join(' ');
const site=d=>{const p=String(d).toLowerCase().replace(/^www\./,'').split('.');return p.slice(-(p.length>2&&p.at(-2).length<=3?3:2)).join('.')};
export function classify(t){if(t.length<25||t.length>240)return null;if(assault(t))return 'Security coverage';if(voice(t))return 'Leader statements';if(noise.test(t))return null;return event.test(t)&&kinds.find(([,re])=>re.test(t))?.[0]||macroRole(t)}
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
// What makes a headline a new development instead of a retelling: more of something, a different number, or the situation turning.
const numbers={one:1,two:2,three:3,four:4,five:5,six:6,seven:7,eight:8,nine:9,ten:10,eleven:11,twelve:12,dozen:12},count=t=>new Set((t.toLowerCase().replace(/(\d),(\d)/g,'$1$2').match(/\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|dozen)\b/g)||[]).map(x=>numbers[x]??+x).filter(n=>!(n>=1990&&n<=2100))),turn=t=>/\b(?:resum\w*|reopen\w*|lift(?:s|ed)?|restor\w*|end(?:s|ed)|free[ds]?|releas\w+|suspends? \w+ (?:blockade|attacks?|strikes?))\b/i.test(t.replace(/\b(?:ceasefire|truce)\s+(?:ends?|ended)\b/gi,''));
export function changed(t,was){const a=count(t),b=count(was);return /\b(?:more(?! than)|another|second|third|fresh|again|further)\b/i.test(t)&&!/\b(?:more(?! than)|another|second|third|fresh|again|further)\b/i.test(was)||a.size>0&&b.size>0&&![...a].some(n=>b.has(n))||turn(t)!==turn(was)}
// Someone in a position to know is named in the headline.
const official=/\b(?:ukmto|imo|maritime (?:agency|authority|security)|coast guard|navy|army|military|ministry|minister|president|central bank|police|government|authorit(?:y|ies)|regulator)\b/i;
// A story counts as confirmed when enough outlets wrote their own headline. The same headline on many sites is one copy.
// A big story is shown at once as an early report. Waiting for a second outlet used to cost hours.
export function stories(pool,old=[],covered=[],now=Date.now(),perDay=44,perRun=6,perRole=6){
 const hour=60*min,out=old.filter(s=>now-s.at<3*864e5&&classify(s.title)===s.role&&!(s.early&&now-s.at>6*hour)).map(s=>({...s})),groups=[];
 for(const r of [...pool].sort((a,b)=>a.at-b.at)){const g=groups.find(g=>g.role===r.role&&g.rows.some(x=>alike(x.t,r.t))&&!g.rows.some(x=>apart(x.t,r.t)));g?g.rows.push(r):groups.push({role:r.role,rows:[r]})}
 const read=rows=>{const byWording=new Map();for(const r of rows)if(!byWording.has(plainTitle(r.t)))byWording.set(plainTitle(r.t),r);const own=[];for(const r of byWording.values())if(!own.some(o=>o.d===r.d||same(o.t,r.t)))own.push(r);const sites=[...new Set(rows.map(r=>r.d))];return {own:own.length,sites:sites.sort((a,b)=>known.includes(b)-known.includes(a)).slice(0,5),count:sites.length,best:[...rows].sort((a,b)=>(known.includes(b.d)-known.includes(a.d))||a.at-b.at)[0]}};
 // The listed story that most of these headlines match, if any.
 const closest=(list,rows)=>{let best=-1,most=0;list.forEach((s,i)=>{const n=rows.some(r=>apart(s.title,r.t))?0:rows.filter(r=>alike(s.title,r.t)).length;if(n>most){most=n;best=i}});return best};
 // A strike by or on a major power: two separate reports are enough, and no daily share holds it back.
 const grave=t=>assault(t)&&weigh({title:t,role:'Security coverage',outlets:4}).score>=80,large=s=>grave(s.title)||!s.early&&weigh({title:s.title,role:s.role,outlets:s.outlets}).score>=80;
 const fresh=[],early=[];
 for(const g of groups){
  const need=g.rows.some(r=>grave(r.t))?2:outletsNeeded[g.role]||2,i=closest(out,g.rows);
  if(i>=0){
   const s=out[i],all=read(g.rows);if(s.early&&all.own>=need){delete s.early;Object.assign(s,{outlets:all.own,sites:all.sites,count:all.count})}
   // The newest headline takes over when the story has moved on. Its first report stays on record as "since".
   const next=g.rows.filter(r=>r.at>=s.at+2*hour&&now-r.at<4*hour&&alike(r.t,s.title)&&changed(r.t,s.title)),n=read(next);
   if(next.length&&(n.own>=2||official.test(n.best.t)||known.includes(n.best.d)))out[i]={title:n.best.t,url:n.best.u,at:next[0].at,role:g.role,outlets:n.own,sites:n.sites,count:n.count,since:s.since||s.at,dated:3,...(n.own<2?{early:true}:{})};
   continue;
  }
  if(covered.some(t=>g.rows.some(r=>alike(t,r.t))))continue;
  const a=read(g.rows),x={title:a.best.t,url:a.best.u,at:g.rows[0].at,role:g.role,outlets:a.own,sites:a.sites,count:a.count};
  if(a.own>=need)fresh.push(x);
  else if(now-x.at<3*hour&&(a.count>=2||known.includes(a.best.d)||official.test(x.title))&&weigh({title:x.title,role:x.role}).score>=60)early.push({...x,early:true});
 }
 const room=Math.min(perRun,perDay-out.filter(s=>now-s.at<864e5).length);
 // Each subject has its own daily share, so one war or one market cannot crowd out the rest.
 const used={};for(const s of out)if(now-s.at<864e5)used[s.role]=(used[s.role]||0)+1;
 // The daily shares never hold back a story big enough to be Major.
 const fits=s=>(used[s.role]=(used[s.role]||0)+1)<=perRole,ranked=fresh.sort((a,b)=>b.outlets-a.outlets||b.count-a.count),must=ranked.filter(large).slice(0,3),sure=[...must,...ranked.filter(s=>!must.includes(s)).filter(fits).slice(0,Math.max(0,room-must.length))],first=early.sort((a,b)=>large(b)-large(a)).filter(s=>large(s)||fits(s)).slice(0,Math.max(early.some(large)?1:0,Math.min(3,room-sure.length,8-out.filter(s=>s.early).length)));
 return [...out,...sure,...first].sort((a,b)=>b.at-a.at);
}
const force=/\b(?:strikes?|struck|attack\w*|bomb\w*|missiles?|drones?|shell\w*|mines?|explo\w+|fire|hit(?:s|ting)?|seiz\w+)\b/i;
// When the world first wrote about it, from the app's own headline index. A story is as old as its first report, not as its second.
export function firstReport(x,rows){let at=x.at;const w=words(x.title),close=t=>{const y=words(t);let n=0;for(const v of w)if(y.has(v))n++;return n>=4&&n/Math.min(w.size,y.size)>=.55&&!apart(x.title,t)&&(!force.test(x.title)||force.test(t))},near=rows.filter(r=>r.at<x.at&&close(r.title)&&!changed(x.title,r.title)).sort((a,b)=>b.at-a.at);for(const r of near){if(at-r.at>16*60*min)break;at=r.at}return at}
// The earliest index entry with this very headline, used to undo a wrong time before looking again.
export function ownTime(x,rows){const own=rows.filter(r=>r.url===x.url||same(r.title,x.title)&&!changed(x.title,r.title)&&(!force.test(x.title)||force.test(r.title)));const at=own.length?Math.min(...own.map(r=>r.at)):x.at;return at-x.at>6*60*min?at:x.at}
// Files are named by the clock, every 15 minutes. A new one can be missing for up to an hour, so the latest ones are tried on every run and older ones every 12 minutes for 2 hours, then skipped.
export function gdeltFiles(s,now=Date.now()){
 const newest=Math.floor((now-5*min)/(15*min))*15*min,done=new Set(s?.done||[]),tried=s?.tried||{},out=[];
 for(let t=newest-(s?.from?7:3)*15*min;t<=newest;t+=15*min){const k=timeStamp(t);if(!(s?.from>k)&&!done.has(k)&&!(now-tried[k]<(newest-t<60*min?2.5:11.5)*min))out.push(k)}
 return out.slice(-4);
}
export const gdeltDue=(s,now=Date.now())=>gdeltFiles(s,now).length>0||!s?.todo||s.todo.length>0;
export async function gdelt(s,download,covered,now=Date.now(),store=()=>{}){
 const files=gdeltFiles(s,now),done=new Set(s.done||[]),tried=Object.fromEntries(Object.entries(s.tried||{}).filter(([k])=>now-stampTime(k)<3*60*min));
 s.from??=files[0];
 let pool=(s.pool||[]).map(r=>({...r,role:classify(r.t)})).filter(r=>r.role&&now-r.at<12*60*min),bad='';
 for(const k of files){tried[k]=now;try{const f=readFile(await download(base+k+'.gkg.csv.zip'),stampTime(k));pool.push(...f.rows);store(f.index);s.read=f.total;done.add(k);s.latest=now}catch(e){if(!/HTTP 404/.test(e.message))bad=(e.cause?.code||e.message)+' for '+k}}
 // Four older files a run until the past week is covered. A missing one is skipped.
 for(const k of backlog(s,now).splice(0,4))try{store(readFile(await download(base+k+'.gkg.csv.zip'),stampTime(k)).index)}catch{}
 s.done=[...done].sort().slice(-14);s.tried=tried;s.pool=pool.sort((a,b)=>a.at-b.at).slice(-3000);
 const out=stories(s.pool,s.value||[],covered,now);
 if(bad)throw Error(bad);if(s.latest?now-s.latest>2*60*min:Object.keys(tried).length>=8)throw Error('No new GDELT file for 2 hours');
 return out;
}
