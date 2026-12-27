// Fixed roles and verifiable input IDs. Never use a model to fill gaps in a feed.
import {series,areas,feeds,airURL,oilURL} from './feeds.mjs';
import {relate,digest} from './track.mjs';
const hour=3600000;
export const recent=(t,now,ttl)=>Number.isFinite(t)&&t<=now+60000&&now-t<=ttl;
export function distance(a,b){
 const r=Math.PI/180;
 return 12742*Math.asin(Math.min(1,Math.sqrt(Math.sin((a.lat-b.lat)*r/2)**2+Math.cos(a.lat*r)*Math.cos(b.lat*r)*Math.sin((a.lon-b.lon)*r/2)**2)));
}
// Each tracked thing has one manager. Specialists are rule filters that feed it.
export const tracks=[
 ['airspace','Airspace notices',['FAA routing','Aviation coverage']],['airports','Airport delays',['Airport disruptions']],['flights','Flights',['Flight samples']],
 ['vessels','Vessels',['Coastal AIS','Maritime press','Shipping coverage','Canal notices']],['chokepoints','Tanker chokepoints',['Tanker transits']],['petroleum','US petroleum',['Crude stocks','Reserve stocks','Refined products','Energy coverage']],
 ['hazards','Storms and disasters',['Cyclones','Disaster alerts']],['security','Security and conflict',['Security coverage']],['policy','Government and trade rules',['FAA rulemaking','Transport releases','Executive statements','World news','Sanctions and export controls','Trade coverage','Regional press']],
 ['metals','Metals and mining',['Metals coverage']],['food','Food and farming',['Food coverage']],['economy','Central banks and economies',['Central bank','Official statements','Economy coverage']],['industry','Chips and industry',['Company data','Industry coverage']],
 ['leaders','Leaders and what they say',['Leader posts','Leader statements']]
].map(([id,name,roles])=>({id,name,roles}));
export const cleanTrack=s=>String(s||'').replace(/[^\p{L}\p{N} .-]/gu,'').replace(/\s+/g,' ').trim().slice(0,40);
export const trackId=name=>'my-'+digest(name.toLowerCase());
const matcher=name=>{const known=geo.find(([n])=>n.toLowerCase()===name.toLowerCase())||[['Miami',geo[0][1]]].find(([n])=>n.toLowerCase()===name.toLowerCase());
 return known?known[1]:new RegExp('(?<![\\p{L}\\p{N}])'+name.replace(/[.*+?^${}()|[\]\\]/g,'\\$&')+'(?![\\p{L}\\p{N}])','iu')};
// Route notices routinely mention altitude restrictions, so FAA text has its own narrower list.
const faaSignificant=/special operations|\bclosure|\bclosed\b|evacuat|shutdown|suspen(?:ded|sion)|security/i;
const significant=/special operations|closure|closed|evacuat|shutdown|suspend|strike|blockade|restrict|embargo|sanction|force majeure|supply disruption|hurricane|typhoon/i;
// Several feeds from one agency are one publisher, so they cannot corroborate each other.
const publisher=k=>({faa:'FAA',nas:'FAA',register:'FAA',transport:'US DOT',policy:'White House',hazards:'GDACS',storms:'NHC',world:'BBC',shipping:'Maritime Executive',gdelt:'GDELT outlets',fed:'Federal Reserve',fedrules:'Federal Reserve',ships:'Fintraffic',transits:'IMF'}[k]||(k?.startsWith('air')?'ADSB.lol':'EIA'));
export const geo=[['South Florida',/\b(?:K?MIA|FLL|Miami|Fort Lauderdale|South Florida)\b/i],['Houston',/\b(?:K?IAH|Houston)\b/i],['Los Angeles',/\b(?:K?LAX|Los Angeles)\b/i],['Panama',/\bPanama\b/i],['Singapore',/\bSingapore\b/i],['Suez',/\bSuez\b/i],['Hormuz',/\bHormuz\b/i],['Dubai',/\b(?:Dubai|DXB)\b/i],['Baltic',/\b(?:Helsinki|Finland|Baltic)\b/i]];
export const places=[...geo,['Miami',geo[0][1]],['San Francisco',/\bSFO\b/],['Denver',/\bDEN\b/]];
export function compile(state,now=Date.now()){
 const facts=[],links=[],s=state.sources,read=k=>s[k]?.value??[];
 const add=(role,id,title,at,url,priority=0,extra={})=>{
  const source=extra.source;
  const bad=s[source]?.error||!recent(s[source]?.fetched,now,Math.max(3*s[source]?.period,600000));
  if(facts.some(x=>x.id===id)){let n=2;while(facts.some(x=>x.id===id+'-'+n))n++;id+='-'+n}
  const f={role,id,title,at,url,priority:bad?0:priority,...extra,stale:!!bad||!!extra.stale};
  if(f.stale)f.priority=0;
  facts.push(f);return f;
 };
 const routes=read('faa').filter(x=>x.end?x.end>now:recent(x.at,now,24*hour));
 const threads=relate(read('faa'));
 for(const x of routes){
  const link=threads.get(x.key),closed=['superseded','cancelled'].includes(link.state);
  const text=x.title+' '+(x.remarks||'');
  const p=closed?0:link.state==='cancellation'?1:faaSignificant.test(text)?3:link.state==='active'&&/FCA RQD|ROUTE RQD|GROUND STOP|GROUND DELAY|AIRSPACE FLOW/.test(text)?1:0;
  add('FAA routing','FAA-'+x.key,(x.element?x.element+' · ':'')+x.title,x.at,x.url,p,{source:'faa',remarks:x.remarks,start:x.start,end:x.end,extension:x.extension,
   thread:link.thread||undefined,status:link.state,by:link.by&&'FAA-'+link.by,replaces:link.replaces&&'FAA-'+link.replaces,basis:link.basis});
 }
 for(const x of read('nas'))add('Airport disruptions','NAS-'+x.airport+'-'+digest(x.reason),x.airport+' · '+x.reason+(x.avg?' · '+x.avg+' average':''),x.at,feeds.nas,1,{source:'nas',stale:!recent(x.at,now,15*60000)});
 const ships=read('ships').filter(x=>recent(x.at,now,15*60000));
 const tankers=ships.filter(x=>x.kind==='Tanker');
 if(s.ships?.fetched)add('Coastal AIS','AIS','Finnish coverage · '+ships.length+' recent vessel positions, '+tankers.length+' classified tankers',ships[0]?.at||s.ships.fetched,feeds.ships,0,{source:'ships',stale:!ships.length||!!s.metadata?.error||!s.metadata?.fetched});
 const aircraft=[];
 for(const area of Object.keys(areas)){
  const key='air'+area,source=s[key];if(!source?.fetched)continue;
  const rows=read(key).filter(x=>recent(x.at,now,180000));
  aircraft.push(...rows);
  const count=rows.length,prev=state.history[key]?.findLast(x=>x.at<=now-15*60000&&x.at>now-20*60000);
  const text=area+' · '+count+' airline-style callsigns within 65 NM'+(prev?' vs '+prev.count+' about 15 min ago':'');
  add('Flight samples','AIR-'+area,text,source.fetched,airURL(area),prev?.count>=20&&count>0&&count<prev.count*.5?2:0,{source:key,stale:!count||!recent(source.fetched,now,180000)});
 }
 for(const x of read('transits')){
  add('Tanker transits','IMF-'+x.name.replace(/\W+/g,'-'),x.name+' · '+x.tankers+' tanker transits of '+x.total+(x.change!=null?' ('+(x.change>0?'+':'')+x.change+'% vs prior 7-day average)':''),Date.parse(x.day),feeds.transits,Math.abs(x.change)>=40&&x.mean>=10?2:0,{source:'transits',stale:!recent(Date.parse(x.day),now,10*24*hour),period:'daily, delayed'});
 }
 for(const code of Object.keys(series)){
  const x=s[code]?.value;if(!x)continue;
  add(code==='WCSSTUS1'?'Reserve stocks':/gasoline|distillate/i.test(x.name)?'Refined products':'Crude stocks',code,
   x.name+' · '+(x.kb/1000).toFixed(3)+'M bbl ('+(x.delta>0?'+':'')+(x.delta/1000).toFixed(3)+'M week over week)',Date.parse(x.day),oilURL(code),Math.abs(x.delta)>=3000?2:1,{source:code,stale:!recent(Date.parse(x.day),now,14*24*hour),period:'week ending',release:x.release});
 }
 for(const [key,role] of Object.entries({policy:'Executive statements',transport:'Transport releases',register:'FAA rulemaking',world:'World news',shipping:'Maritime press',storms:'Cyclones',hazards:'Disaster alerts'})){
  for(const x of read(key)){
   if(!recent(x.at,now,(key==='register'||key==='transport'?14:3)*24*hour))continue;
   const urgent=x.level==='Red'||x.level==='Orange';
   const fact=add(x.type==='TC'?'Cyclones':role,key+'-'+digest((x.url||'')+x.title),x.title,x.at,x.url||feeds[key],urgent?2:significant.test(x.title)?1:0,{source:key,description:x.description});
   if(x.type==='TC'&&recent(x.at,now,12*hour)&&!fact.stale&&facts.some(f=>f.id==='AIS'&&!f.stale)){
    const close=tankers.filter(t=>distance(t,x)<=250);
    if(close.length)links.push({ids:[fact.id,'AIS'],text:close.length+' tanker position(s) within 250 km of a reported cyclone point. Check wind forecasts before inferring disruption.',priority:3,publishers:2});
   }
  }
 }
 for(const x of read('gdelt'))if(recent(x.at,now,3*24*hour))add(x.role,'world-'+digest(x.url+x.title),x.title,x.at,x.url,significant.test(x.title)?1:0,{source:'gdelt',...(x.since?{since:x.since}:{}),description:x.early?(x.count>1?'Early report on '+x.sites.join(', ')+', likely from one original source.':'Early report from '+x.sites[0]+'.')+' No second outlet has confirmed it yet.':'Reported by '+x.outlets+' outlets in their own words when first listed: '+x.sites.join(', ')+(x.count>x.sites.length?' and '+(x.count-x.sites.length)+' more':'')+'.'});
 for(const [key,x] of Object.entries(s).filter(([,v])=>v.macro).flatMap(([k,v])=>(Array.isArray(v.value)?v.value:[]).map(x=>[k,x])))if(recent(x.at,now,3*24*hour))add(s[key].macro.role,key+'-'+digest((x.url||'')+x.title),x.title,x.at,x.url,1,{source:key,description:[x.summary,s[key].macro.from].filter(Boolean).join(' '),home:s[key].macro.home,homeSize:s[key].macro.size});
 for(const key of ['fed','fedrules'])for(const x of read(key))if(recent(x.at,now,3*24*hour))add('Central bank','fed-'+digest(x.url+x.title),x.title,x.at,x.url,/FOMC statement|emergency|unscheduled|intermeeting/i.test(x.title)?2:1,{source:key,description:'Published by the Federal Reserve.',home:'United States',homeSize:3});
 const geo=[['South Florida',/\b(?:K?MIA|FLL|Miami|Fort Lauderdale|South Florida)\b/i],['Houston',/\b(?:K?IAH|Houston)\b/i],['Los Angeles',/\b(?:K?LAX|Los Angeles)\b/i],['Panama',/\bPanama\b/i],['Singapore',/\bSingapore\b/i],['Suez',/\bSuez\b/i],['Hormuz',/\bHormuz\b/i],['Dubai',/\b(?:Dubai|DXB)\b/i],['Baltic',/\b(?:Helsinki|Finland|Baltic)\b/i]];
 facts.sort((a,b)=>b.priority-a.priority||b.at-a.at);
 for(const [place,pattern] of geo){
  const hits=facts.filter(f=>!f.stale&&!['superseded','cancelled','cancellation'].includes(f.status)&&recent(f.at,now,24*hour)&&pattern.test((f.title+' '+(f.remarks||'')).replaceAll('_',' ')));
  // Facts are already sorted, so the first hit per feed is its strongest.
  const unique=[...new Map(hits.toReversed().map(f=>[f.source,f])).values()].sort((a,b)=>b.priority-a.priority||b.at-a.at);
  const publishers=new Set(unique.map(f=>publisher(f.source))).size;
  if(unique.length>1&&unique[0].priority>0)links.push({ids:unique.map(f=>f.id),text:place+' · '+unique.map(f=>f.role).join(' + ')+(publishers>1?'. Same region within 24h, '+publishers+' publishers':'. Same region within 24h, one publisher, so not corroboration')+'. This does not establish a cause or prove compliance with a reroute.',priority:publishers>1?unique[0].priority:1,publishers});
 }
 links.sort((a,b)=>b.priority-a.priority);
 const healthy=Object.fromEntries(Object.entries(s).map(([k,x])=>[k,!x.error&&recent(x.fetched,now,Math.max(3*x.period,600000))]));
 const pickTop=(rows,n)=>rows.slice(0,n).map(x=>x.id);
 const managers=tracks.map(({id,name,roles})=>({id,name,workers:roles.map(role=>{
  const rows=facts.filter(x=>x.role===role&&!x.stale);
  return {role,count:rows.length,ids:pickTop(rows,roles.length===1?5:3)};
 })}));
 for(const name of state.tracks||[]){
  const re=matcher(name),rows=facts.filter(x=>!x.stale&&re.test([x.title,x.remarks,x.description].filter(Boolean).join(' ').replaceAll('_',' ')));
  managers.push({id:trackId(name),name,custom:true,workers:[...new Set(rows.map(x=>x.role))].map(role=>({role,count:rows.filter(x=>x.role===role).length,ids:pickTop(rows.filter(x=>x.role===role),2)}))});
 }
 return {at:now,facts,links,managers,ships,aircraft,healthy};
}
