// The lead pins a few key stories, keeps them at hand and attaches related releases as they arrive. Fixed rules, no model. AGPL-3.0-only.
import {eligible,safeURL} from '../hosted/data.mjs';
import {matters} from './read.mjs';
import {classify} from './gdelt.mjs';
import {N} from './world.mjs';
import {weigh} from './macro.mjs';
const day=864e5,news=new Set(['World news','Maritime press','Executive statements','Transport releases','Shipping coverage','Energy coverage','Aviation coverage','Security coverage','Metals coverage','Food coverage','Economy coverage','Trade coverage','Industry coverage','Central bank','Regional press','Canal notices']),alerts=new Set(['Disaster alerts','Cyclones']);
// Names that can tie two stories together, with one fixed point each. A pin sits at country or sea level, never at a guessed spot.
const broad=new Set(['United States','China','UK','India']),groups=new Set(['Houthis','Hezbollah','Hamas','Strait of Hormuz','Red Sea','Suez Canal','Panama Canal']);
const S=[['ships',/\b(?:tankers?|ships?|vessels?|seafarers?|ferry|ferries|cargo|maritime|coast guard|shipping|ports?|canal|strait)\b/i],['aviation',/\b(?:airports?|airspace|airlines?|flights?|aircraft|travel)\b/i],['energy',/\b(?:oil|crude|refiner\w+|pipelines?|LNG|diesel|fuel|gas|power grid|opec\+?)\b/i],['security',/\b(?:NATO|troops|airspace|ceasefire|truce|peace (?:deal|talks)|invasion|military|nuclear)\b/i],['interest rates and money',/\b(?:central bank|interest rates?|inflation|default|currency|bank rate|FOMC|monetary policy)\b/i],['metals',/\b(?:copper|nickel|lithium|iron ore|alumin(?:i)?um|steel|rare[- ]earths?|uranium|mining|mines?)\b/i],['food',/\b(?:wheat|corn|rice|soy\w*|palm oil|coffee|cocoa|sugar|grains?|fertili[sz]ers?|crops?|harvest)\b/i],['trade',/\b(?:tariffs?|sanctions?|export (?:ban|controls?|curbs)|trade (?:deal|war|talks)|embargo)\b/i],['chips',/\b(?:semiconductors?|chips?|chipmakers?|TSMC|foundry)\b/i]];
// Sea mines are weapons, never a mining site.
export const seaMine=t=>/\b(?:naval|sea) mines?\b|\b(?:hit\w*|str(?:ikes?|iking|uck)|laid|lays?|laying|clear\w*|sweep\w*)\b[^.]{0,25}\bmines?\b|\bmine(?:d|sweep\w*| (?:attack|blast))\b|\bmines?\b[^.]{0,30}\b(?:strait|hormuz|red sea|black sea|gulf|shipping lanes?)\b/i.test(t)&&/\b(?:tankers?|ships?|vessels?|strait|hormuz|naval|navy|sea|gulf|shipping)\b/i.test(t);
const K=[['labor action',/\b(?:walkout|union|workers? strike|dock strike)\b/i],['attack',/\b(?:strikes?|attack\w*|missiles?|drones?|bomb\w*|shell\w*|seiz\w*)\b/i],['accident',/\b(?:collid\w*|collision|capsiz\w*|sank|sinks?|sinking|aground|crash\w*|explosion|fire)\b/i],['severe weather',/\b(?:storms?|snow|flood\w*|hurricane|typhoon|cyclone|landslides?|quake|earthquake)\b/i],['unrest',/\b(?:protests?|unrest|riots?|blockade)\b/i],['closure',/\b(?:clos(?:ed|es|ure)|shut\w*|suspend\w*|halt\w*|outage)\b/i]];
const label={'labor action':'labor action',attack:'attacks or seizures',accident:'accidents','severe weather':'severe weather',unrest:'unrest',closure:'closures'},home={Houthis:'Yemen',Hezbollah:'Lebanon',Hamas:'Gaza'};
const words=r=>[r.title,r.article?.quote,r.article?.reply].filter(Boolean).join(' ');
export function traits(r){
 const all=words(r),mined=seaMine(r.title),kinds=[...new Set([...K.filter(([,re])=>re.test(r.title)).map(([n])=>n),...(mined?['attack']:[])])];
 return {names:N.filter(([,re])=>re.test(all)).map(([n])=>n),subjects:S.filter(([n,re])=>re.test(r.title)&&!(mined&&n==='metals')).map(([n])=>n),kinds:kinds.includes('labor action')?['labor action']:kinds};
}
const share=(a,b)=>a.filter(x=>b.includes(x));
// Says exactly what two stories have in common, or nothing. This never claims that one caused the other.
export function relation(a,b){
 const x=traits(a),y=traits(b),n=share(x.names,y.names),s=share(x.subjects,y.subjects),k=share(x.kinds,y.kinds),tight=n.filter(v=>!broad.has(v));
 if(n.length&&s.length&&k.length)return {same:tight.length>0,why:'Same place and topic: '+n[0]+', '+label[k[0]]+', '+s[0]+'.'};
 if(tight.length&&(s.length||k.length))return {why:'Both mention '+tight[0]+'. Shared topic: '+(label[k[0]]||s[0])+'.'};
 const g=tight.find(v=>groups.has(v));if(g)return {why:'Both mention '+g+'.'};
 if(s.length&&k.length&&s[0]!=='energy')return {pattern:true,why:'Not the same story. Similar topic elsewhere: '+label[k[0]]+', '+s[0]+'.'};
 return null;
}
// Macro weight decides ties and more: a small-market story needs far more behind it to be pinned.
export function strength(r,links=0){const base=rawStrength(r,links),w=r.impact||weigh(r);return base?base+(w.level==='Major'?2:w.level==='Minor'?-2:0):0}
function rawStrength(r,links=0){
 if(alerts.has(r.role))return r.priority>=2?3+Math.min(2,links):0;
 if(!news.has(r.role)||/^Early report/.test(r.remarks||''))return 0;
 const t=traits(r),core=t.subjects.length&&t.kinds.length;if(!core&&!(r.priority>=1&&links>=2&&t.names.length))return 0;
 return (core?2:1)+(matters(r.title,[r.article?.quote,r.article?.reply])?2:0)+(r.article?.basis==='full'?1:0)+(r.priority>=1?1:0)+Math.min(2,links);
}
// The first place named in the headline, else in the quotes. Groups are shown at the country they are based in.
function spot(r){const hits=N.map(([n,re,lat,lon])=>[n,lat,lon,r.title.search(re),words(r).search(re)]).filter(h=>h[4]>=0).sort((a,b)=>(home[a[0]]?1:0)-(home[b[0]]?1:0)||(a[3]<0?1e6+a[4]:a[3])-(b[3]<0?1e6+b[4]:b[3]))[0];return hits&&{place:home[hits[0]]||hits[0],lat:hits[1],lon:hits[2]}}
// World coverage must still pass the current topic filter, so a stricter filter also clears old pins.
const onTopic=r=>!/ coverage$/.test(r.role||'')||classify(r.title)===r.role;
const small=(r,at)=>({id:r.id,title:String(r.title).slice(0,200),url:safeURL(r.url),role:r.role,track:r.track,releasedAt:r.releasedAt,at});
function describe(p){
 const n=p.links.length,near=p.links.filter(l=>!l.pattern),far=n-near.length,pubs=new Set([p.role,...p.links.map(l=>l.role)]).size,t=p.traits;
 p.why='Pinned as '+(t.kinds[0]?(/^[aeiou]/.test(t.kinds[0])?'an ':'a ')+t.kinds[0]+' story'+(t.subjects[0]?' about '+t.subjects[0]:''):'a key alert')+(p.place?' in '+(/^(?:United States|UK|UAE|Philippines|DR Congo|Strait|Red Sea|Black Sea|Baltic Sea|Suez|Panama Canal|Malacca)/.test(p.place)?'the ':'')+p.place:'')+'.';
 p.text=n?[near.length?near.length+(near.length===1?' related report':' related reports'):'',far?far+(far===1?' similar event elsewhere':' similar events elsewhere'):''].filter(Boolean).join(' and ')+' so far, from '+pubs+(pubs===1?' publisher':' publishers')+'. Newest: '+[...p.links].sort((a,b)=>b.releasedAt-a.releasedAt)[0].title+'. Sharing a topic does not prove they are connected.':'Nothing related has come in yet. Every new release is checked against it.';
 if(p.open)p.text+=' Still open: '+p.open+'.';
 return p;
}
export function updatePins(old,reports,items,now=Date.now(),max=5){
 const have=new Map(reports.map(r=>[r.id,r])),pool=[...items.map(x=>have.get(x.id)||x)].filter(r=>onTopic(r)&&(news.has(r.role)||alerts.has(r.role)&&r.priority>=1)&&eligible(r,now));
 // A pin lasts three days after its latest news, two weeks at most. Pattern matches do not extend it.
 let pins=(Array.isArray(old)?old:[]).filter(p=>p?.id&&onTopic(p)&&Array.isArray(p.links)&&now-p.pinnedAt<14*day&&now-p.freshAt<3*day);
 const attach=(p,r)=>{
  if(r.id===p.id||p.links.some(l=>l.id===r.id||l.title===r.title))return false;const m=relation(p.source,r);if(!m)return false;
  p.links.push({...small(r,now),why:m.why,...(m.pattern?{pattern:true}:{}),...(m.same?{same:true}:{})});if(!m.pattern)p.freshAt=Math.max(p.freshAt,r.releasedAt);return true;
 };
 for(const p of pins)p.links=p.links.filter(onTopic);
 // A corrected first report time reaches pins and their links too.
 {const at=new Map(items.map(x=>[x.id,x.releasedAt]));for(const p of pins)for(const x of [p,...p.links])if(at.get(x.id)<x.releasedAt||at.get(x.id)&&/coverage$/.test(x.role))x.releasedAt=at.get(x.id)}
 for(const p of pins){const r=have.get(p.id);if(r?.article&&r.article.basis!=='none')p.source={title:r.title,article:{quote:r.article.quote,reply:r.article.reply}}}
 const count=r=>pool.filter(x=>x.id!==r.id&&relation(r,x)&&!relation(r,x).pattern).length;
 const fresh=pool.filter(r=>now-r.releasedAt<day&&!pins.some(p=>p.id===r.id||relation(p.source,r)?.same)).map(r=>({r,s:strength(r,count(r))})).filter(x=>x.s>=3).sort((a,b)=>b.s-a.s||b.r.releasedAt-a.r.releasedAt);
 for(const {r,s} of fresh){
  if(pins.some(p=>relation(p.source,r)?.same))continue; // Same story: it joins the pin instead of becoming another one.
  if(pins.length>=max){const weak=pins.reduce((a,b)=>a.strength<=b.strength?a:b);if(weak.strength>=s)continue;pins=pins.filter(p=>p!==weak)}
  const source={title:r.title,article:r.article?{quote:r.article.quote,reply:r.article.reply}:undefined},at=spot(source);
  pins.push({...small(r,now),pinnedAt:now,freshAt:r.releasedAt,strength:s,source,links:[],place:r.place||at?.place||'',lat:r.lat??at?.lat??null,lon:r.lon??at?.lon??null});
 }
 for(const p of pins){
  p.links=p.links.filter(l=>!l.live);for(const r of pool)attach(p,r);
  // A US winter storm pin also shows airports the FAA lists for weather right now.
  const q=traits(p.source);
  if(q.names.includes('United States')&&q.kinds.includes('severe weather')&&q.subjects.includes('aviation'))for(const r of reports.filter(r=>/^(?:FAA routing|Airport disruptions)$/.test(r.role)&&/Reason given: (?:wind|snow|weather|thunder|low clouds)/.test(r.text||'')&&eligible(r,now)).slice(0,3))p.links.push({...small({...r,title:r.headline||r.title},now),live:true,why:'The FAA gives weather as the reason. It does not name this storm.'});
  const near=p.links.filter(l=>!l.pattern).sort((a,b)=>b.releasedAt-a.releasedAt).slice(0,8),far=p.links.filter(l=>l.pattern).sort((a,b)=>b.releasedAt-a.releasedAt).slice(0,3);p.links=[...near,...far];
  p.traits=traits(p.source);p.open=/investigat/i.test(p.source.article?.reply||'')?'the cause is under investigation':'';
  p.until=Math.min(p.pinnedAt+14*day,p.freshAt+3*day);describe(p);
 }
 return pins.sort((a,b)=>b.strength-a.strength||b.freshAt-a.freshAt);
}
