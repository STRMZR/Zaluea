// Shared freshness rules for the watcher and the phone.
const day=86400000;
export function eligible(r,now=Date.now()){
 if(!r||typeof r.id!=='string'||!r.id||!Number.isFinite(r.releasedAt)||r.releasedAt>now||['superseded','cancelled'].includes(r.status))return false;
 if(r.ends!=null&&(!Number.isFinite(r.ends)||r.ends<=now))return false;
 const age=now-r.releasedAt;
 if(age>=3*day||(!r.ends&&(r.role==='FAA routing'||r.track==='airspace')&&age>=day/2))return false;
 const month=String(r.url||'').match(/\/(20\d\d)[/-](0[1-9]|1[012])(?:[/-]|$)/);
 if(month&&Date.UTC(+month[1],+month[2],1)<now-3*day)return false;
 return true;
}
export function safeURL(value){
 try{const u=new URL(value);return ['http:','https:'].includes(u.protocol)?u.href:''}catch{return ''}
}
export function activeRows(current,rows,now=Date.now()){
 const active=new Map(current.items.filter(x=>x?.id).map(x=>[x.id,x]));
 const seen=new Set();
 return rows.filter(r=>{
  if(!eligible(r,now)||seen.has(r.id))return false;
  const x=active.get(r.id);
  if(!x||!eligible(x,now)||r.title!==x.title||(r.remarks||'')!==(x.remarks||'')||(r.ends||0)!==(x.ends||0))return false;
  seen.add(r.id);return true;
 });
}
// Pinned stories stay available after their report ages out, with the related items the lead attached.
function addPins(list,reports,normalize,now){
 const pins=[];
 for(const p of Array.isArray(list)?list:[]){
  if(typeof p?.id!=='string'||typeof p.title!=='string'||!Array.isArray(p.links)||!(p.until>now)||!Number.isFinite(p.releasedAt)||!Number.isFinite(p.pinnedAt))continue;
  let r=reports.find(x=>x.id===p.id);if(!r){r={...normalize(p),at:p.pinnedAt,text:String(p.source?.article?.quote?'It said: “'+p.source.article.quote+'”':'Headline only.'),level:'routine'};reports.push(r)}
  if(r.lat==null&&Number.isFinite(p.lat)&&Number.isFinite(p.lon)&&Math.abs(p.lat)<=90&&Math.abs(p.lon)<=180)Object.assign(r,{lat:p.lat,lon:p.lon});
  r.pin={why:String(p.why||''),text:String(p.text||''),at:p.pinnedAt,until:p.until,links:p.links.filter(l=>typeof l?.title==='string'&&Number.isFinite(l.releasedAt)).map(l=>({...l,url:safeURL(l.url),why:String(l.why||'')}))};pins.push(r);
 }
 return pins;
}
export function snapshot(current,rows,now=Date.now(),pinList=[]){
 if(!Number.isFinite(current?.at)||!Array.isArray(current.items)||!Array.isArray(rows))throw Error('Invalid watcher snapshot');
 const normalize=r=>({...r,posted:r.releasedAt,url:safeURL(r.url),title:String(r.title||''),kind:'release',
  ...(!Number.isFinite(r.lat)||!Number.isFinite(r.lon)||Math.abs(r.lat)>90||Math.abs(r.lon)>180?{lat:null,lon:null}:{})});
 const releases=current.items.filter(x=>eligible(x,now)).map(normalize);
 const matching=activeRows(current,rows,now).filter(x=>typeof x.report==='string'&&x.report.trim()&&Number.isFinite(x.at));
 const reports=matching.filter(x=>x.level==='important'||now-x.releasedAt<day).map(x=>({...normalize(x),title:String(x.headline||x.title||''),text:String(x.text||x.report)})).sort((a,b)=>b.at-a.at);
 const pins=addPins(pinList,reports,normalize,now);
 const ids=new Set(reports.map(r=>r.id));
 const waiting=new Set(Array.isArray(current.waiting)?current.waiting:releases.map(r=>r.id));
 const complete=r=>!r.related||Array.isArray(r.related)&&r.related.every(id=>ids.has(id));
 const ties=[],talk=[];
 for(const r of reports){
  if(complete(r)&&typeof r.brief==='string')for(const id of r.related||[])if(id!==r.id)ties.push({a:r.id,b:id,why:r.brief});
  for(const l of Array.isArray(r.links)?r.links:[])if(ids.has(l?.id)&&l.id!==r.id&&typeof l.why==='string')ties.push({a:r.id,b:l.id,why:l.why});
  for(const m of Array.isArray(r.talk)?r.talk:[])if(typeof m.q==='string'&&typeof m.a==='string'&&Number.isFinite(m.at)&&(!m.ref||ids.has(m.ref)))talk.push({...m,url:safeURL(m.url)});
 }
 for(const p of pins)talk.push({from:'lead',to:p.track,q:'I am pinning “'+p.title+'”. Tell me when anything related comes in.',a:p.pin.text,at:p.pin.at,done:p.pin.at+1,url:'',ref:p.id});
 const b=reports.find(r=>complete(r)&&typeof r.brief==='string'&&r.brief.trim());
 return {releases:releases.filter(x=>waiting.has(x.id)),reports,pins,done:new Set(matching.map(x=>x.id)),ties,talk:talk.sort((a,b)=>a.at-b.at),brief:lead(reports,pins)||(b?{text:b.brief,at:b.at}:null)};
}
// The lead's combined brief: longest delays first, then the newest other important reports, using the managers' own headlines.
export function lead(reports,pins=[]){
 const top=reports.filter(r=>r.level==='important'&&r.headline);if(!top.length&&!pins.length)return null;
 const held=top.filter(r=>r.delay>=60).sort((a,b)=>b.delay-a.delay),others=top.filter(r=>!(r.delay>=60)).filter(r=>!pins.includes(r)).sort((a,b)=>b.releasedAt-a.releasedAt),routes=others.filter(r=>/^Required route: /.test(r.headline)),rest=others.filter(r=>!routes.includes(r)).slice(0,3);
 const special=routes.filter(r=>/special operations/i.test(r.remarks||'')).length;
 const text=[pins.length?'Pinned: '+pins.slice(0,2).map(p=>p.title).join('. ')+(pins.length>2?'. And '+(pins.length-2)+' more':'')+'.':'',held.length?(held.length===1?'One airport has':held.length+' airports have')+' average delays of an hour or more: '+held.slice(0,4).map(r=>(r.place||r.title)+' ('+r.delay+' minutes)').join(', ')+(held.length>4?' and '+(held.length-4)+' more':'')+'.':'',rest.length?rest.map(r=>r.headline).join('. ')+'.':'',routes.length?routes.length+(routes.length===1?' high-priority required flight route is':' high-priority required flight routes are')+' in force.'+(special?' '+(special===routes.length?'All':special)+' cite special operations, with no further explanation.':''):''].filter(Boolean).join(' ');
 return {text,held,rest,routes:routes.length,special,at:Math.max(...top.map(r=>r.at),...pins.map(p=>p.pin.at))};
}
