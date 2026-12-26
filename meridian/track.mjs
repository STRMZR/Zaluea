// Meridian state that outlives one review: advisory threads, evidence versions, hypotheses, claim checks. AGPL-3.0-only.
import {createHash} from 'node:crypto';
const hour=3600000,day=24*hour;
export const digest=s=>createHash('sha256').update(String(s)).digest('hex').slice(0,10);

// ---- FAA advisory threads. The FAA numbers every message separately, so a reissue shares a NAME or control element, not a number.
const cancels=/\b(?:CNX|CNXD|CANCEL(?:S|ED|LED|LATION)?)\b/i,tentative=/\bPROPOSED\b|\b(?:RQD|RMD|ROUTE|FCA) ?PLN\b|\bPLN\b/i;
export function threadKey(x){
 const t=x.title,name=t.match(/NAME:\s*(\S.*?)\s*\/\s*CONSTRAINED/i)?.[1];
 if(name)return 'name:'+name.toUpperCase().replace(/_MODIFIED$/,'');
 const program=t.match(/GROUND STOP|GROUND DELAY|AIRSPACE FLOW/i)?.[0];
 if(program&&x.element)return 'program:'+program.toUpperCase()+':'+x.element;
 const volcano=t.match(/VOLCANIC ACTIVITY BULLETIN - .+/i)?.[0];
 return volcano?'volcano:'+volcano.toUpperCase():null;
}
const together=(a,b)=>a.start&&a.end&&b.start&&b.end?a.start<b.end&&b.start<a.end:Math.abs(a.at-b.at)<=12*hour;
export function relate(rows){
 const out=new Map(),open=new Map(),done=[];
 const order=[...rows].sort((a,b)=>a.at-b.at||a.key.localeCompare(b.key,'en',{numeric:true}));
 for(const x of order){
  const thread=threadKey(x),me={thread,state:tentative.test(x.title)?'proposed':'active'};
  out.set(x.key,me);
  const mark=(old,state,basis)=>{const o=out.get(old.key);if(o.state==='cancelled')return;o.state=state;o.by=x.key;o.basis=basis};
  const body=[x.title,x.remarks,x.changes].filter(Boolean).join(' ');
  // Explicit reference: "REPLACES ADVZY 019", "CANCELS ADVZY 019".
  for(const m of body.matchAll(/\b(REPLAC\w*|AMEND\w*|SUPERSED\w*|CANCEL\w*|CNX)\b[^.\d]{0,40}?\bAD(?:V?ZY|VISORY)\s*#?(\d{1,3})\b/gi)){
   const old=done.findLast(o=>+o.num===+m[2]&&x.at-o.at<=day);if(!old)continue;
   const cancel=/^C/i.test(m[1]);
   mark(old,cancel?'cancelled':'superseded','explicit');
   if(cancel&&cancels.test(x.title))me.state='cancellation';else me.replaces=old.key;
   if(!me.thread)me.thread=out.get(old.key).thread;
  }
  const prior=(open.get(thread)||[]).filter(o=>together(o,x));
  if(thread&&cancels.test(x.title)){me.state='cancellation';for(const o of prior)if(out.get(o.key).state!=='superseded')mark(o,'cancelled','same name')}
  else if(thread&&prior.length){
   // A proposal never displaces a program that is already active.
   for(const o of prior)if(['active','proposed'].includes(out.get(o.key).state)&&!(me.state==='proposed'&&out.get(o.key).state==='active')){mark(o,'superseded','same name');me.replaces=o.key;me.basis??='same name'}
  }
  if(thread)open.set(thread,[...(open.get(thread)||[]),x]);
  done.push(x);
 }
 return out;
}

// ---- Evidence versions. Text behind an ID can change; a review must say which text it read.
const sampled=new Set(['Flight samples','Coastal AIS']);
export const signature=f=>digest(JSON.stringify([f.title,f.remarks||'',f.end||0,f.status||'']));
export function observe(state,facts,now=Date.now()){
 const all=state.versions??={};
 for(const f of facts){
  if(f.stale||sampled.has(f.role))continue;
  const hash=signature(f),v=all[f.id]??={n:0,rows:[]};
  if(v.rows.at(-1)?.hash!==hash){v.n++;v.rows.push({v:v.n,hash,seenAt:now,title:f.title,remarks:f.remarks,end:f.end,status:f.status});v.rows=v.rows.slice(-6)}
  v.last=now;f.version=v.n;
 }
 for(const [id,v] of Object.entries(all))if(now-v.last>7*day)delete all[id];
 return facts;
}

// ---- Hypotheses. One per open subject per specialist, updated by rule. A status describes the reporting, never a cause.
export const checks={
 'FAA routing':'Cancellation, expiry or a replacement notice ends it. Matching NAS delays would show impact, not motive.',
 'Airport disruptions':'Ends when the airport leaves the NAS list.',
 'Flight samples':'A receiver outage gives the same drop. Compare the next samples and NAS delays.',
 'Tanker transits':'Later daily counts back near the 7-day mean would weaken it. Counts are delayed and revised.',
 'Crude stocks':'Next weekly EIA release.','Reserve stocks':'Next weekly EIA release.','Refined products':'Next weekly EIA release.',
 'Cyclones':'Next official bulletin.','Disaster alerts':'Next GDACS update for the same event.'
};
const terminal=new Set(['cancelled','ended','no longer listed']);
export function hypothesize(state,view,now=Date.now()){
 const all=state.hypotheses??={},byKey=new Map();
 const rank=f=>['superseded','proposed'].includes(f.status)?0:1;
 for(const f of view.facts){
  if(f.stale)continue;
  const key=f.role+'|'+(f.thread||f.id),old=byKey.get(key);
  if(!old||rank(f)>rank(old)||(rank(f)===rank(old)&&f.at>old.at))byKey.set(key,f);
 }
 const set=(h,status,why)=>{if(h.status===status)return;h.log.push({at:now,from:h.status,to:status,why});h.log=h.log.slice(-8);h.status=status};
 const reported=f=>{
  if(f.status==='cancellation'||f.status==='cancelled')return ['cancelled',f.title];
  const link=view.links.find(l=>l.ids.includes(f.id)&&l.publishers>1);
  return link?['co-reported',link.text]:['single publisher','No independent publisher matched'];
 };
 const chosen=new Map();
 for(const [key,f] of byKey)if(f.priority>=1&&f.status!=='cancellation'){const n=chosen.get(f.role)||[];n.push([key,f]);chosen.set(f.role,n)}
 for(const [role,items] of chosen)for(const [key,f] of items.sort((a,b)=>b[1].priority-a[1].priority||b[1].at-a[1].at).slice(0,5))
  all[key]??={role,first:now,cycles:0,misses:0,status:'new',log:[],check:checks[role]||'A correction, retraction or contrary official statement.'};
 for(const [key,h] of Object.entries(all)){
  const f=byKey.get(key);
  if(f){
   const [status,why]=reported(f);
   Object.assign(h,{statement:f.title,id:f.id,version:f.version,source:f.source,end:f.end,url:f.url,last:now,misses:0});h.cycles++;
   set(h,status,why);
  }else if(!terminal.has(h.status)){
   if(h.end&&h.end<=now)set(h,'ended','Published end time passed');
   else if(!view.healthy[h.source])set(h,'source unavailable','Feed failing or late. Absence means nothing here.');
   else if(++h.misses>=2)set(h,'no longer listed','Missing from two consecutive healthy reviews');
  }
  if(now-h.last>7*day)delete all[key];
 }
 return Object.entries(all).map(([key,h])=>({key,...h})).sort((a,b)=>terminal.has(a.status)-terminal.has(b.status)||b.last-a.last||a.first-b.first);
}

// ---- Alerts. One alert per subject, then again only if what it says has changed.
export function alertsFor(state,facts,now=Date.now()){
 const known=state.alerted??={},out=[],old=new Set(state.seen||[]);
 for(const f of [...facts].sort((a,b)=>a.at-b.at)){
  if(f.stale||f.role==='Flight samples'||f.status==='superseded'||f.status==='cancelled')continue;
  const key=f.thread||f.id,prior=known[key],sig=digest([f.title,f.end||0,f.status||''].join('|')),text=digest(f.remarks||'');
  if(prior&&(prior.at>f.at||prior.sig===sig&&(prior.text===text||!prior.remarks))){if(prior.at<=f.at)Object.assign(prior,{text,remarks:!!f.remarks});prior.last=now;continue}
  if(f.priority<2&&!(prior&&f.status==='cancellation'))continue;
  known[key]={sig,text,remarks:!!f.remarks,at:f.at,last:now};
  if(!prior&&old.has([f.role,f.at,f.title,f.remarks].join('|')))continue; // Alerted by the previous version of this file format.
  out.push({...f,change:f.status==='cancellation'?'Cancelled':prior?'Updated':'New',seenAt:now});
 }
 for(const [k,v] of Object.entries(known))if(now-v.last>7*day)delete known[k];
 return out;
}

// ---- Claim check. Rejects wording the cited text does not contain. Passing is necessary, not proof of a conclusion.
const regions=(()=>{const names=new Intl.DisplayNames(['en'],{type:'region',fallback:'none'}),out=new Set(['Gaza','Crimea','Kremlin','Pentagon','Europe','Africa','Asia']);
 for(let a=65;a<91;a++)for(let b=65;b<91;b++){const n=names.of(String.fromCharCode(a,b));if(n&&!['United States','Unknown Region','World'].includes(n))out.add(n)}return out})();
const loaded=/\b(?:because of|caused|causing|due to|in response to|led to|resulted? in|linked to|motivated|retaliat\w*|militar\w*|invasion|attack\w*|covert|classified|divert\w*|smuggl\w*|sanction\w*|terror\w*|destined|bound for)\b/gi;
const plain=new Set('January February March April June July August September October November December Monday Tuesday Wednesday Thursday Friday Saturday Sunday Federal Aviation Administration Aviation Shipping Petroleum Weather Government Finnish Finland Meridian Coastal Reserve Commercial Rules Evidence Reports'.toLowerCase().split(' '));
const digits=s=>(s.match(/\d[\d,]*(?:\.\d+)?/g)||[]).map(x=>x.replaceAll(',','').replace(/^0+(?=\d)/,''));
const escape=s=>s.replace(/[.*+?^${}()|[\]\\]/g,'\\$&');
export function unsupported(summary,evidence,{places=[],count=0,extra=''}={}){
 const text=(evidence.map(f=>[f.title,f.remarks,f.description,f.asOf,f.ends,f.period].filter(Boolean).join(' ')).join(' ')+' '+extra).replaceAll('_',' '),low=text.toLowerCase(),bad=[];
 const numbers=new Set(digits(text));
 // FAA times are packed as DDHHMM; allow the parts to be quoted separately.
 for(const [,d,h,m] of text.matchAll(/\b(\d\d)(\d\d)(\d\d)\b/g))for(const x of [d,h,m,h+m])numbers.add(x.replace(/^0+(?=\d)/,''));
 for(const n of digits(summary))if(!numbers.has(n)&&!(Number.isInteger(+n)&&+n<=count))bad.push('number '+n);
 const known=new Set(places.filter(([,p])=>p.test(text)).flatMap(([n])=>n.toLowerCase().split(' ')));
 const missing=w=>!low.includes(w.toLowerCase())&&!known.has(w.toLowerCase());
 for(const n of regions)if(new RegExp('\\b'+escape(n)+'\\b').test(summary)&&missing(n))bad.push('place '+n);
 for(const [,w] of summary.matchAll(/(?<=[a-z0-9,;] )([A-Z][a-z]{3,})\b/g))if(missing(w)&&!plain.has(w.toLowerCase())&&!bad.includes('place '+w))bad.push('name '+w);
 for(const [w] of summary.matchAll(loaded))if(!low.includes(w.toLowerCase()))bad.push('claim "'+w.toLowerCase()+'"');
 return [...new Set(bad)];
}
