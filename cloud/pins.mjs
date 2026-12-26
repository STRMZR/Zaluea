// The lead pins a few key stories, keeps them at hand and attaches related releases as they arrive. Fixed rules, no model. AGPL-3.0-only.
import {eligible,safeURL} from '../hosted/data.mjs';
import {matters} from './read.mjs';
import {classify} from './gdelt.mjs';
const day=864e5,news=new Set(['World news','Maritime press','Executive statements','Transport releases','Shipping coverage','Energy coverage','Aviation coverage']),alerts=new Set(['Disaster alerts','Cyclones']);
// Names that can tie two stories together, with one fixed point each. A pin sits at country or sea level, never at a guessed spot.
const N=[['South Korea',/South Korea|Korean-flagged|\bKorea Coast Guard|\bBusan\b/,36,127.8],['North Korea',/North Korea|Pyongyang/,40,127],['Japan',/\bJapan|Tokyo\b/,36.5,138],['Taiwan',/\bTaiwan/,23.7,121],['China',/\bChina|\bChinese|Beijing/,35,104],['Philippines',/Philippine|Manila/,12.9,121.8],['Indonesia',/Indonesia/,-2.5,118],['Malacca Strait',/Malacca/,2.5,101.5],['Singapore',/Singapore/,1.35,103.8],['India',/\bIndian?\b(?! Ocean)/,22,79],['Bangladesh',/Bangladesh/,23.7,90.3],['Pakistan',/Pakistan/,30,69.5],['Australia',/Australia/,-25,134],
 ['Strait of Hormuz',/Hormuz/,26.6,56.3],['Red Sea',/Red Sea|Bab.el.Mandeb/,18,40],['Suez Canal',/\bSuez/,30.5,32.3],['Panama Canal',/Panama/,9.1,-79.7],['Black Sea',/Black Sea|Bosphorus/,43.4,34],['Baltic Sea',/\bBaltic/,58,20],
 ['Houthis',/Houthi/,15.4,44.2],['Hezbollah',/Hezbollah/,33.9,35.5],['Hamas',/\bHamas\b/,31.4,34.4],['Yemen',/Yemen/,15.4,44.2],['Lebanon',/Leban|Beirut/,33.9,35.5],['Israel',/\bIsrael/,31.5,34.9],['Gaza',/\bGaza/,31.4,34.4],['Iran',/\bIran/,32.5,53.7],['Iraq',/\bIraq/,33,44],['Syria',/\bSyria/,35,38.5],['Saudi Arabia',/Saudi|Jizan/,24,45],['Turkey',/\bTurkey\b|Turkish|Türkiye/,39,35],['Qatar',/\bQatar/,25.3,51.2],['UAE',/\bUAE\b|Emirates|Dubai/,24.3,54.3],
 ['Ukraine',/Ukrain|Zelensky|Kyiv|Odesa/,49,32],['Russia',/Russia|Kremlin|Moscow/,56,38],['Finland',/Finland|Finnish/,62,26],['Poland',/\bPoland|\bPolish\b/,52,19],['Germany',/German/,51,10],['UK',/\bUK\b|Britain|British/,53,-1.5],['France',/\bFrance\b|\bFrench\b/,46.5,2.5],['Italy',/\bItal(?:y|ian)/,42.8,12.5],['Greece',/\bGree(?:ce|k)\b/,39,22],['Norway',/Norw/,61,9],['Spain',/\bSpain|Spanish/,40,-3.7],
 ['Nigeria',/Nigeria(?!n?\s*border)/,9,8],['Somalia',/Somali/,5,46],['DR Congo',/Congo/,-3,23.5],['Egypt',/\bEgypt/,27,30],['Libya',/\bLibya/,27,17],['Sudan',/\bSudan/,15,30],['South Africa',/South Africa/,-29,24],
 ['Venezuela',/Venezuel/,7,-66],['Cuba',/\bCuban?\b/,21.7,-79],['Mexico',/\bMexic/,23.6,-102],['Ecuador',/Ecuador/,-1.5,-78.5],['Brazil',/\bBrazil/,-10,-52],['Argentina',/Argentin/,-34,-64],['Canada',/\bCanad/,56,-106],['United States',/\bUS\b|\bU\.S\.|United States|American\b/,39.8,-98.6]];
const broad=new Set(['United States','China','UK','India']),groups=new Set(['Houthis','Hezbollah','Hamas','Strait of Hormuz','Red Sea','Suez Canal','Panama Canal']);
const S=[['ships',/\b(?:tankers?|ships?|vessels?|seafarers?|ferry|ferries|cargo|maritime|coast guard|shipping|ports?|canal|strait)\b/i],['aviation',/\b(?:airports?|airspace|airlines?|flights?|aircraft|travel)\b/i],['energy',/\b(?:oil|crude|refiner\w+|pipelines?|LNG|diesel|fuel|gas|power grid|opec\+?)\b/i]];
const K=[['labor action',/\b(?:walkout|union|workers? strike|dock strike)\b/i],['attack',/\b(?:strikes?|attack\w*|missiles?|drones?|bomb\w*|shell\w*|seiz\w*)\b/i],['accident',/\b(?:collid\w*|collision|capsiz\w*|sank|sinks?|sinking|aground|crash\w*|explosion|fire)\b/i],['severe weather',/\b(?:storms?|snow|flood\w*|hurricane|typhoon|cyclone|landslides?|quake|earthquake)\b/i],['unrest',/\b(?:protests?|unrest|riots?|blockade)\b/i],['closure',/\b(?:clos(?:ed|es|ure)|shut\w*|suspend\w*|halt\w*|outage)\b/i]];
const label={'labor action':'labor action',attack:'attacks or seizures',accident:'accidents','severe weather':'severe weather',unrest:'unrest',closure:'closures'},home={Houthis:'Yemen',Hezbollah:'Lebanon',Hamas:'Gaza'};
const words=r=>[r.title,r.article?.quote,r.article?.reply].filter(Boolean).join(' ');
export function traits(r){
 const all=words(r),kinds=K.filter(([,re])=>re.test(r.title)).map(([n])=>n);
 return {names:N.filter(([,re])=>re.test(all)).map(([n])=>n),subjects:S.filter(([,re])=>re.test(r.title)).map(([n])=>n),kinds:kinds.includes('labor action')?['labor action']:kinds};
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
export function strength(r,links=0){
 if(alerts.has(r.role))return r.priority>=2?3+Math.min(2,links):0;
 if(!news.has(r.role))return 0;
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
