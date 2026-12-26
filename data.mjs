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
export function snapshot(current,rows,now=Date.now()){
 if(!Number.isFinite(current?.at)||!Array.isArray(current.items)||!Array.isArray(rows))throw Error('Invalid watcher snapshot');
 const normalize=r=>({...r,posted:r.releasedAt,url:safeURL(r.url),title:String(r.title||''),kind:'release',
  ...(!Number.isFinite(r.lat)||!Number.isFinite(r.lon)||Math.abs(r.lat)>90||Math.abs(r.lon)>180?{lat:null,lon:null}:{})});
 const releases=current.items.filter(x=>eligible(x,now)).map(normalize);
 const matching=activeRows(current,rows,now).filter(x=>typeof x.report==='string'&&x.report.trim()&&Number.isFinite(x.at));
 const reports=matching.filter(x=>x.level==='important'||now-x.releasedAt<day).map(x=>({...normalize(x),text:x.report})).sort((a,b)=>b.at-a.at);
 const ids=new Set(reports.map(r=>r.id));
 const waiting=new Set(Array.isArray(current.waiting)?current.waiting:releases.map(r=>r.id));
 const complete=r=>!r.related||Array.isArray(r.related)&&r.related.every(id=>ids.has(id));
 const ties=[],talk=[];
 for(const r of reports){
  if(complete(r)&&typeof r.brief==='string')for(const id of r.related||[])if(id!==r.id)ties.push({a:r.id,b:id,why:r.brief});
  for(const m of Array.isArray(r.talk)?r.talk:[])if(typeof m.q==='string'&&typeof m.a==='string'&&Number.isFinite(m.at)&&(!m.ref||ids.has(m.ref)))talk.push({...m,url:safeURL(m.url)});
 }
 const b=reports.find(r=>complete(r)&&typeof r.brief==='string'&&r.brief.trim());
 return {releases:releases.filter(x=>waiting.has(x.id)),reports,done:new Set(matching.map(x=>x.id)),ties,talk:talk.sort((a,b)=>a.at-b.at),brief:b?{text:b.brief,at:b.at}:null};
}
