// GDELT's 15-minute world news files, cut down to transport and energy stories that several outlets wrote up separately. AGPL-3.0-only.
// Data: The GDELT Project, https://www.gdeltproject.org/
import {inflateRawSync} from 'node:zlib';
const min=60000,base='http://data.gdeltproject.org/gdeltv2/';
export const stampTime=s=>Date.UTC(+s.slice(0,4),s.slice(4,6)-1,+s.slice(6,8),+s.slice(8,10),+s.slice(10,12)),timeStamp=t=>new Date(t).toISOString().replace(/\D/g,'').slice(0,14);
const kinds=[
 ['Shipping coverage',/\b(?:oil tankers?|tankers?|cargo ships?|container ships?|bulk carriers?|merchant (?:ships?|vessels?)|commercial (?:ships?|vessels?)|vessels?|shipping|seafarers?|ports?|strait|canal|red sea|hormuz|houthis?)\b/i],
 ['Energy coverage',/\b(?:refiner(?:y|ies)|pipelines?|crude|opec\+?|lng|oil ?fields?|oil (?:exports?|output|production|supply|terminal|facility|facilities|depot|rig)|natural gas|gas (?:field|exports?|supply|terminal)|power grid|strategic petroleum)\b/i],
 ['Aviation coverage',/\b(?:airspace|airports?|airlines?|flights|air traffic)\b/i]];
const event=/\b(?:attack\w*|struck|strikes?|hit by|missiles?|drones?|seiz\w+|hijack\w*|collid\w+|collision|sank|sinks?|sinking|capsiz\w+|aground|explo\w+|fires?|blaze|clos(?:ed|es|ure|ing)|shut\w*|halt\w*|suspend\w*|block\w*|sanction\w*|embargo\w*|outages?|disrupt\w*|divert\w*|reroute\w*|evacuat\w*|spill\w*|leak\w*|cancel\w*|ground(?:ed|s) flights|stranded|cuts? (?:output|production)|raises? output|output (?:cut|hike)|reopen\w*|resum\w*|force majeure|violat\w+)\b/i;
// Local accidents, opinion, sport, company promotion and price commentary.
const noise=/\b(?:tanker truck|fuel truck|lorry|highway|motorway|water tanker|milk|trucker|drug|cocaine|marijuana|smuggl\w*|arrest\w*|robbe\w*|lawsuit|recipe|review|podcast|opinion|editorial|explainer|quiz|horoscope|price target|stocks? to (?:buy|watch)|dividend|earnings|shares? of|nyse|nasdaq|analysts?|market size|forecast 20\d\d|webinar|awards?|wins? contract|partnership|celebrat\w*|anniversary|movie|film|game|football|cricket|airport road|port st|passport|usb|sports?|horror|passenger (?:arrested|kicked)|unruly|baggage|tsa)\b/i;
const known=['reuters.com','apnews.com','bloomberg.com','ft.com','wsj.com','aljazeera.com','cnbc.com','theguardian.com','nytimes.com','washingtonpost.com','cnn.com','dw.com','france24.com','lloydslist.com','gcaptain.com','splash247.com','tradewindsnews.com','hellenicshippingnews.com','seatrade-maritime.com','oilprice.com','rigzone.com','spglobal.com','upstreamonline.com','argusmedia.com','offshore-energy.biz','simpleflying.com','flightglobal.com','aviationweek.com','japantimes.co.jp','straitstimes.com','scmp.com','koreaherald.com','thenationalnews.com','timesofisrael.com','abc.net.au','cbc.ca','npr.org','cbsnews.com','nbcnews.com','abcnews.go.com','axios.com','politico.com'];
const ent={amp:'&',quot:'"',apos:"'",lt:'<',gt:'>',nbsp:' '},decode=s=>s.replace(/&#(x?)([\da-f]+);/gi,(m,x,n)=>{const c=parseInt(n,x?16:10);return c>31&&c<0x110000?String.fromCodePoint(c):' '}).replace(/&(\w+);/g,(m,n)=>ent[n]??' ');
export const tidy=s=>decode(decode(s)).replace(/\s+/g,' ').replace(/\s+[|–—•·-]\s+[^|–—•·]{2,45}$/,'').replace(/\s+[|•·]\s+.*$/,'').trim();
const stop=new Set('the and for are with from that this has have was were will its into after over amid says said new more than near off about against their they his her out who why how what when where could may but not all one two three first off'.split(' '));
const stem=w=>w.length>5?w.replace(/(?:ing|ed|es|s)$/,''):w.replace(/s$/,''),words=t=>new Set((t.toLowerCase().normalize('NFKD').match(/[a-z0-9]{3,}/g)||[]).filter(w=>!stop.has(w)).map(stem));
export function alike(a,b){const x=words(a),y=words(b);let n=0;for(const w of x)if(y.has(w))n++;return n>=3&&n/Math.min(x.size,y.size)>=.5}
const plainTitle=t=>[...words(t)].sort().join(' ');
const site=d=>{const p=String(d).toLowerCase().replace(/^www\./,'').split('.');return p.slice(-(p.length>2&&p.at(-2).length<=3?3:2)).join('.')};
export function classify(t){if(t.length<25||t.length>240||noise.test(t)||!event.test(t))return null;return kinds.find(([,re])=>re.test(t))?.[0]||null}
// One zip entry -> article rows that pass the topic filter.
export function readFile(buf,at){
 if(buf.readUInt32LE(0)!==0x04034b50)throw Error('Unexpected GDELT file');
 const start=30+buf.readUInt16LE(26)+buf.readUInt16LE(28),raw=inflateRawSync(buf.subarray(start),{maxOutputLength:2e8}).toString('utf8'),out=[];let total=0;
 for(const line of raw.split('\n')){
  const c=line.split('\t');if(c[2]!=='1'||!/^https?:\/\//.test(c[4]||''))continue;total++;
  const t=tidy(line.match(/<PAGE_TITLE>(.*?)<\/PAGE_TITLE>/)?.[1]||''),role=t&&classify(t);
  if(role)out.push({t,d:site(c[3]),u:c[4].slice(0,400),at,role});
 }
 if(!total)throw Error('Empty GDELT file');return {rows:out,total};
}
// A story counts when at least two outlets wrote their own headline. The same headline on many sites is one copy.
export function stories(pool,old=[],covered=[],now=Date.now(),perDay=14,perRun=3){
 const out=old.filter(s=>now-s.at<3*864e5),groups=[];
 for(const r of [...pool].sort((a,b)=>a.at-b.at)){const g=groups.find(g=>g.role===r.role&&g.rows.some(x=>alike(x.t,r.t)));g?g.rows.push(r):groups.push({role:r.role,rows:[r]})}
 const fresh=[];
 for(const g of groups){
  const byWording=new Map();for(const r of g.rows)if(!byWording.has(plainTitle(r.t)))byWording.set(plainTitle(r.t),r);
  const independent=new Set([...byWording.values()].map(r=>r.d)),sites=[...new Set(g.rows.map(r=>r.d))];
  if(independent.size<2||covered.some(t=>g.rows.some(r=>alike(t,r.t)))||out.some(s=>g.rows.some(r=>alike(s.title,r.t))))continue;
  const best=[...g.rows].sort((a,b)=>(known.includes(b.d)-known.includes(a.d))||a.at-b.at)[0];
  fresh.push({title:best.t,url:best.u,at:g.rows[0].at,role:g.role,outlets:independent.size,sites:sites.sort((a,b)=>known.includes(b)-known.includes(a)).slice(0,5),count:sites.length});
 }
 const room=Math.min(perRun,perDay-out.filter(s=>now-s.at<864e5).length);
 return [...out,...fresh.sort((a,b)=>b.outlets-a.outlets||b.count-a.count).slice(0,Math.max(0,room))].sort((a,b)=>b.at-a.at);
}
// Asks for the index only when a new file should exist, then downloads only files not read yet.
export async function gdelt(s,download,covered,now=Date.now()){
 const grab=async u=>{try{return await download(u)}catch(e){throw Error((e.cause?.code||e.message)+' for '+u.split('/').at(-1))}},index=(await grab(base+'lastupdate.txt')).toString('utf8'),last=index.match(/\/(\d{14})\.gkg\.csv\.zip/)?.[1];if(!last)throw Error('GDELT index unavailable');
 const have=s.stamp?stampTime(s.stamp):stampTime(last)-15*min,todo=[];
 for(let t=stampTime(last);t>have&&todo.length<4;t-=15*min)todo.unshift(t);
 let pool=(s.pool||[]).filter(r=>now-r.at<12*60*min),read=0,failed=0;
 for(const t of todo)try{const f=readFile(await grab(base+timeStamp(t)+'.gkg.csv.zip'),t);pool.push(...f.rows);read+=f.total}catch(e){failed++;if(todo.length===1)throw e}
 if(todo.length&&failed===todo.length)throw Error('GDELT files unavailable');
 s.stamp=last;s.pool=pool.slice(-1500);s.read=read||s.read;
 return stories(s.pool,s.value||[],covered,now);
}
export const gdeltDue=(s,now=Date.now())=>!s?.stamp||now-stampTime(s.stamp)>=17*min;
