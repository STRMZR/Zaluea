const $=s=>document.querySelector(s),tabs=['Brief','Managers','Alerts','Setup'];
let data,tab='Brief',offline=false,note='',open=new Set();
const h=(tag,props={},...kids)=>{const n=document.createElement(tag);for(const [k,v] of Object.entries(props))if(k==='class')n.className=v;else if(k.startsWith('aria-')||k==='role')n.setAttribute(k,v);else n[k]=v;n.append(...kids.flat().filter(x=>x!=null&&x!==''));return n};
const time=t=>new Date(t).toLocaleString([],{...(new Date(t).toDateString()!==new Date().toDateString()?{month:'short',day:'numeric'}:{}),hour:'numeric',minute:'2-digit',timeZoneName:'short'});
const link=(text,url)=>/^https?:\/\//.test(url||'')?h('a',{href:url,target:'_blank',rel:'noopener noreferrer'},text):h('span',{},text);
// FAA titles are packed codes. Lead with the notice name and keep the original beneath it.
const plain=t=>{const m=t.match(/^(ROUTE|FCA) (RQD|RMD|PLN|FYI).*?NAME:\s*(?:FCA\w+:)?(\S+)/);return m?({RQD:'Required',RMD:'Recommended',PLN:'Planned',FYI:'Information'})[m[2]]+' route: '+m[3].replaceAll('_',' '):t};
const refs=ids=>h('div',{class:'refs'},(ids||[]).map(id=>{const e=data.report?.evidence?.find(x=>x.id===id);return e?link(id+' ↗',e.url):null}));
async function send(path,body){
 try{const r=await fetch('../'+path,{method:'POST',headers:{'Content-Type':'application/json','X-Meridian':'phone'},body:JSON.stringify(body||{})}),j=await r.json();note=r.ok?'':j.error||'That did not work. Try again.';await refresh();return r.ok}
 catch{note='The computer running Meridian did not answer.';render()}
}
const state=r=>!r?['Waiting','']:r.failed?['AI unavailable','warn']:r.rejected&&r.mode!=='AI'?['Rules, AI text rejected','warn']:r.skipped?['Not needed this round','']:r.mode==='AI'?[r.held?'No change':'Reported','ai']:r.ids?.length?['Rules','']:['No fresh data',''];
const pages={
 Brief(){
  const r=data.report;if(!r)return [h('p',{class:'lead'},'Collecting the first observations. A brief is written about a minute after Meridian starts.')];
  const fresh=r.reports.filter(x=>x.mode==='AI'&&!x.held);
  return [h('p',{class:'meta'},(r.mode==='AI'?'Written by the lead, '+(data.ai.options.find(o=>o.id===r.provider)?.label||''):'Written by rules')+' · '+time(r.at)+(r.held?' · nothing changed since the last brief':'')),
   h('p',{class:'lead'+(r.summary.length>240?' long':'')},r.summary),refs(r.ids),
   r.failed?h('p',{class:'warn'},'AI unavailable: '+r.failed):'',r.mode!=='AI'&&r.rejected?h('p',{class:'warn'},'The AI text was rejected for unsupported wording: '+r.rejected.join(', ')):'',
   h('button',{class:'go',disabled:data.reviewing,onclick:()=>send('review')},data.reviewing?(data.stage||'Reviewing')+'…':'Review now'),
   fresh.length?h('h2',{},'New from managers'):'',...fresh.map(x=>h('div',{class:'row'},h('b',{},x.name),h('p',{},x.summary)))];
 },
 Managers(){
  const r=data.report;
  return [h('p',{class:'meta'},r?.dispatch.by==='AI'?'The lead assigned '+r.dispatch.assign.length+' managers last round.':'One manager per tracked thing.'),
   ...data.managers.map(m=>{
    const x=r?.reports.find(y=>y.id===m.id),[label,tone]=state(x),count=m.workers.reduce((a,w)=>a+w.count,0);
    const n=h('details',{class:'row',open:open.has(m.id),ontoggle:e=>{e.target.open?open.add(m.id):open.delete(m.id)}},
     h('summary',{},h('b',{},m.name),h('span',{class:'state '+tone},label),h('span',{class:'clip'},x?.summary||'No report yet.')),
     x?.focus?h('p',{class:'focus'},'Lead asked: '+x.focus):'',h('p',{},x?.summary||'This manager reports after the next review.'),refs(x?.ids),
     x?.failed?h('p',{class:'warn'},x.failed):'',x?.rejected?h('p',{class:'warn'},'Rejected wording: '+x.rejected.join(', ')):'',
     h('p',{class:'meta'},count+' fresh observations'+(m.workers.length?' · '+m.workers.map(w=>w.role+' '+w.count).join(', '):'')),
     m.custom?h('button',{class:'quiet',onclick:()=>send('track',{remove:m.id})},'Stop tracking '+m.name):'');
    return n}),
   h('h2',{},'Track something else'),h('p',{class:'meta'},'A place, airport code, ship or topic. It gets its own manager, fed from the sources already collected.'),
   h('form',{onsubmit:async e=>{e.preventDefault();const i=e.target.elements.name;if(await send('track',{name:i.value}))await send('review')}},h('input',{name:'name',placeholder:'Panama, SFO, Hormuz','aria-label':'Thing to track',autocomplete:'off',maxLength:40}),h('button',{},'Track')),
   note?h('p',{class:'warn',role:'alert'},note):''];
 },
 Alerts(){
  return data.alerts.length?data.alerts.slice(0,40).map(a=>h('div',{class:'row'},h('p',{class:'meta'},(a.change||'New')+' · '+a.role+' · '+time(a.at)),link(plain(a.title),a.url),a.remarks?h('p',{},a.remarks):'',plain(a.title)!==a.title?h('p',{class:'meta'},a.title):'')):[h('p',{class:'lead'},'No alerts yet. You get one when something important appears, and another only if it changes.')];
 },
 Setup(){
  const a=data.ai,bad=Object.entries(data.health).filter(([,x])=>x.error);
  return [h('h2',{},'AI for the lead and managers'),h('div',{role:'radiogroup','aria-label':'AI provider'},a.options.map(o=>h('button',{class:'choice',role:'radio','aria-checked':String(o.id===a.id),disabled:!o.ready,onclick:()=>send('provider',{id:o.id})},h('i'),h('b',{},o.label),h('span',{class:'meta'},o.ready?'Uses '+o.via+(o.lead?'. Lead '+o.lead+', managers '+o.manager:''):o.why)))),
   note?h('p',{class:'warn',role:'alert'},note):'',h('p',{class:'meta'},a.calls+' of '+a.limit+' AI calls used today (UTC). Unchanged tracks cost nothing.'),
   h('h2',{},'Phone notifications'),h('p',{class:'meta'},a.push?'On, through ntfy.':'Off. Set MERIDIAN_NTFY on the computer and subscribe to the same topic in the free ntfy app.'),
   h('h2',{},'Sources'),h('p',{class:'meta'},Object.keys(data.health).length-bad.length+' of '+Object.keys(data.health).length+' working.'),...bad.map(([k,x])=>h('div',{class:'row'},h('b',{},k),h('p',{class:'meta'},x.error+(x.fetched?' · last good '+time(x.fetched):''))))];
 }
};
function render(){
 $('#title').textContent=tab;$('#status').textContent=offline?'Offline'+(data?' · '+time(data.at):''):data?(data.reviewing?data.stage||'Reviewing':time(data.at)):'Connecting';$('#status').className=offline?'warn':'';
 $('#tabs').replaceChildren(...tabs.map(t=>h('button',{...(t===tab?{'aria-current':'page'}:{}),onclick:()=>{tab=t;note='';render();scrollTo(0,0)}},t)));
 if(document.activeElement?.name==='name'&&document.activeElement.value)return; // Do not wipe a half-typed name.
 $('#view').replaceChildren(...(data?pages[tab]():[h('p',{class:'lead'},offline?'Cannot reach the computer running Meridian. Check that it is on, Meridian is running, and this phone is on the same network.':'Connecting…')]).filter(x=>x!==''));
}
async function refresh(){
 try{const r=await fetch('../data');if(r.status===401){offline=true;$('#view').textContent='This phone is not paired. Open the link shown on the computer running Meridian.';return}
  const {ships,aircraft,transits,oils,facts,...d}=await r.json();data=d;offline=false;try{localStorage.setItem('last',JSON.stringify(d))}catch{}}
 catch{offline=true}
 render();
}
try{data=JSON.parse(localStorage.getItem('last'))}catch{}
render();refresh();setInterval(()=>{if(!document.hidden)refresh()},15000);document.addEventListener('visibilitychange',()=>{if(!document.hidden)refresh()});
if('serviceWorker' in navigator&&isSecureContext)navigator.serviceWorker.register('sw.js').catch(()=>{});
