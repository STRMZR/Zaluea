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
// The lead's findings about why things are happening. Everything is checked and turned into plain text before it is shown.
function findings(w,now){
 const T=x=>typeof x==='string'?x:'',labels=['Stated','Likely','Possible','Unlikely','No evidence'],E=a=>(Array.isArray(a)?a:[]).filter(e=>T(e?.t)).map(e=>({t:e.t,how:T(e.how),url:safeURL(e.url)}));
 if(!Number.isFinite(w?.at)||now-w.at>6*36e5||!Array.isArray(w.open))return {open:[],past:[],talk:[],lines:{}};
 const open=w.open.filter(p=>T(p?.id)&&T(p.title)&&T(p.verdict)&&Array.isArray(p.causes)).map(p=>({...p,place:T(p.place),given:T(p.given),label:T(p.label),best:T(p.best),flip:T(p.flip),late:T(p.late),searched:T(p.searched?.text),chance:{p:Number.isFinite(p.chance?.p)?p.chance.p:null,text:T(p.chance?.text)},expect:T(p.expect?.text)?{by:p.expect.by,text:p.expect.text}:null,effect:(Array.isArray(p.effect)?p.effect:[]).filter(T),history:(Array.isArray(p.history)?p.history:[]).filter(h=>T(h?.text)&&Number.isFinite(h.at)),members:(Array.isArray(p.members)?p.members:[]).filter(m=>T(m?.name)).map(m=>({...m,fact:T(m.fact),url:safeURL(m.url)})),causes:p.causes.filter(c=>T(c?.name)&&labels.includes(c.label)).map(c=>({name:c.name,label:c.label,for:E(c.for),against:E(c.against)}))}));
 const P=a=>(Array.isArray(a)?a:[]).filter(p=>Number.isFinite(p?.lat)&&Number.isFinite(p.lon)&&Math.abs(p.lat)<=85&&Math.abs(p.lon)<=180&&T(p.name||p.title)),lines={};
 for(const [id,l] of Object.entries(w.lines&&typeof w.lines==='object'?w.lines:{})){const to=P(l?.to),from=P(l?.from);if(to.length&&from.length)lines[id]={to,from,cross:P(l.cross).map(x=>({...x,near:T(x.near),what:T(x.what),place:T(x.place),url:safeURL(x.url)}))}}
 return {open,lines,past:(Array.isArray(w.past)?w.past:[]).filter(p=>T(p?.title)&&T(p.verdict)&&Number.isFinite(p.ended)).map(p=>({...p,result:T(p.result)})),talk:open.flatMap(p=>(Array.isArray(p.talk)?p.talk:[]).filter(m=>T(m?.q)&&T(m.a)&&Number.isFinite(m.at)).map(m=>({...m,url:''})))};
}
export function snapshot(current,rows,now=Date.now(),pinList=[],whyFile=null){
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
 const why=findings(whyFile,now);talk.push(...why.talk);
 for(const p of why.open)if(p.kind==='airports'){const m=p.members.filter(m=>ids.has(m.id));for(const x of m){const r=reports.find(r=>r.id===x.id);r.cause={id:p.id,title:p.title,text:p.verdict}}for(let i=1;i<m.length;i++)ties.push({a:m[i-1].id,b:m[i].id,why:p.title+'.'})}
 const b=reports.find(r=>complete(r)&&typeof r.brief==='string'&&r.brief.trim());
 return {releases:releases.filter(x=>waiting.has(x.id)),reports,pins,why,done:new Set(matching.map(x=>x.id)),ties,talk:talk.sort((a,b)=>a.at-b.at),brief:lead(reports,pins,why)||(b?{text:b.brief,at:b.at}:null)};
}
// Hours since a report first came out. Something still in force, like a flight limit with an end time, is not old news.
export const age=(r,now=Date.now())=>r.ends>now?0:Math.max(0,(now-(r.posted??r.at))/36e5);
// Everything worth the lead's attention in one order. Macro weight leads for the first hours, then a story falls fast: after a day even a top one gives way to fresh news of middling weight.
export const weight=(r,now=Date.now())=>(r.impact?.score||0)-Math.min(55,Math.max(0,age(r,now)-2)*1.8);
export function priorities(reports,pins=[],why={open:[]},now=Date.now()){
 const pinned=new Set(pins.map(p=>p.id)),list=[...reports.filter(r=>r.impact).map(r=>({kind:'report',id:r.id,title:r.title,at:r.posted,score:r.impact.score,level:r.impact.level,why:r.impact.why,track:r.track,s:weight(r,now)+(pinned.has(r.id)?4:0)})),...why.open.filter(p=>p.impact).map(p=>({kind:'why',id:p.id,title:p.title,at:p.since,score:p.impact,level:p.level,why:p.verdict,track:p.track,s:p.impact+2-Math.min(25,(now-p.since)/36e5*.6)}))].sort((a,b)=>b.s-a.s),out=[];
 for(const x of list)if(!out.some(y=>y.title.toLowerCase()===x.title.toLowerCase()))out.push(x);return out;
}
// Macro events and the calendar, checked before they are shown.
export function ledger(f){const T=x=>typeof x==='string'?x:'',ok=e=>T(e?.title)&&Number.isFinite(e.at)&&T(e.track),moves=m=>(Array.isArray(m)?m:[]);return {at:f?.at||0,events:(Array.isArray(f?.events)?f.events:[]).filter(e=>ok(e)&&T(e.id)&&['Major','Significant','Minor'].includes(e.level)).map(e=>({...e,place:T(e.place),region:T(e.region)||'Global',why:T(e.why),url:safeURL(e.url),outlets:Number.isFinite(e.outlets)?e.outlets:0,denial:T(e.denial?.title)?{title:e.denial.title,domain:T(e.denial.domain),url:safeURL(e.denial.url)}:null,moves:moves(e.moves).filter(m=>T(m?.name)&&[1,-1].includes(m.dir))})),upcoming:(Array.isArray(f?.upcoming)?f.upcoming:[]).filter(ok).map(e=>({...e,why:T(e.why),url:safeURL(e.url),moves:moves(e.moves).filter(m=>typeof m==='string')}))}}
// The lead's combined brief: longest delays first, then the newest other important reports, using the managers' own headlines.
export function lead(reports,pins=[],why={open:[]}){
 const main=priorities(reports,pins,why).filter(x=>x.level!=='Minor').slice(0,3);
 const top=reports.filter(r=>r.level==='important'&&r.headline);if(!top.length&&!pins.length)return null;
 const held=top.filter(r=>r.delay>=60).sort((a,b)=>b.delay-a.delay),others=top.filter(r=>!(r.delay>=60)).filter(r=>!pins.includes(r)).sort((a,b)=>b.releasedAt-a.releasedAt),routes=others.filter(r=>/^Required route: /.test(r.headline)),rest=others.filter(r=>!routes.includes(r)).slice(0,3);
 const special=routes.filter(r=>/special operations/i.test(r.remarks||'')).length;
 const told=x=>{const r=x.kind==='report'&&reports.find(r=>r.id===x.id),h=r?Math.round(age(r)):0;return x.title+(h>=6?' ('+h+' hours old)':'')},stalest=main.length&&main.every(x=>{const r=reports.find(r=>r.id===x.id);return r&&age(r)>=12});
 const text=[main.length?(stalest?'Nothing big is new. Still the most important: ':'Most important now: ')+main.map(told).join('. ')+'.':'',!main.length&&pins.length?'Pinned: '+pins.slice(0,2).map(p=>p.title).join('. ')+(pins.length>2?'. And '+(pins.length-2)+' more':'')+'.':'',held.length?(held.length===1?'One airport has':held.length+' airports have')+' average delays of an hour or more: '+held.slice(0,4).map(r=>(r.place||r.title)+' ('+r.delay+' minutes)').join(', ')+(held.length>4?' and '+(held.length-4)+' more':'')+'.':'',rest.length?rest.map(r=>r.headline).join('. ')+'.':'',routes.length?routes.length+(routes.length===1?' high-priority required flight route is':' high-priority required flight routes are')+' in force.'+(special?' '+(special===routes.length?'All':special)+' cite special operations, with no further explanation.':''):''].filter(Boolean).join(' ');
 return {text,held,rest,routes:routes.length,special,at:Math.max(...top.map(r=>r.at),...pins.map(p=>p.pin.at))};
}

// The reviews that the writing model saved, checked before they are shown. A report without one is shown as unreviewed.
export function reviews(f,now=Date.now()){
 const T=x=>typeof x==='string'?x.slice(0,1200):'',byId=new Map(),src=f?.byId&&typeof f.byId==='object'?f.byId:{};
 for(const [id,n] of Object.entries(src))if(T(n?.text)&&Number.isFinite(n.at)&&n.at<=now+6e4)byId.set(id,{text:T(n.text),unknown:T(n.unknown),at:n.at,read:n.read==='article'});
 const l=f?.lead,lead=T(l?.text)&&Number.isFinite(l.at)&&now-l.at<3*36e5?{text:T(l.text),watch:T(l.watch),at:l.at}:null;
 return {byId,lead,model:T(f?.model),at:Number.isFinite(f?.at)?f.at:0};
}
