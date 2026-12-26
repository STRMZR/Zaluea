const $=s=>document.querySelector(s),clock=t=>t?new Date(t).toISOString().slice(0,16).replace('T',' '):'';
function el(parent,tag,text,url){
 const n=document.createElement(tag);n.textContent=text;
 if(url&&/^https?:\/\//.test(url)){n.href=url;n.target='_blank';n.rel='noopener noreferrer'}
 parent.append(n);return n;
}
let data,history=[],tab='Evidence',notify=false,since=Date.now();
const tabs=['Evidence','Hypotheses','FAA','Vessels','Aircraft','Oil','Transits','Alerts','Reports','Sources'];
for(const k of tabs)el($('nav'),'button',k).onclick=()=>{tab=k;$('input').value='';render()};
$('input').oninput=render;
$('#alerts').onclick=async()=>{
 notify=!notify&&'Notification' in window&&await Notification.requestPermission()==='granted';
 $('#alerts').textContent=notify?'Mute alerts':'Alerts off · retry';since=Date.now()
};
$('#run').onclick=async()=>{await fetch('review',{method:'POST',headers:{'X-Meridian':'review'}});await refresh()};
function refs(parent,ids,evidence){
 for(const id of ids||[]){const f=evidence?.find(x=>x.id===id);if(f)el(parent,'a',id+' ↗  ',f.url)}
}
function render(){
 if(!data)return;
 const d=data,rows=$('#rows');rows.replaceChildren();
 for(const b of $('nav').children)b.classList.toggle('active',b.textContent===tab);
 let list=d.facts;
 if(tab==='FAA')list=list.filter(x=>x.source==='faa'||x.source==='register'||x.source==='nas');
 if(tab==='Alerts')list=d.alerts.map(x=>({...x,period:x.change}));
 if(tab==='Hypotheses')list=d.hypotheses.map(x=>({...x,at:x.last,title:x.statement,period:x.status+' · '+x.cycles+' reviews since '+clock(x.first),remarks:'Check: '+x.check+(x.log.length>1?' Last change: '+x.log.at(-1).from+' to '+x.log.at(-1).to+'. '+x.log.at(-1).why:''),end:0}));
 if(tab==='Oil')list=list.filter(x=>x.period==='week ending');
 if(tab==='Transits')list=list.filter(x=>x.source==='transits');
 if(tab==='Reports')list=history.map(x=>({...x,title:x.mode+' · '+x.summary,remarks:x.rejected&&'AI text rejected: '+x.rejected.join(', ')}));
 if(tab==='Sources')list=Object.entries(d.health).map(([k,x])=>({...x,at:x.fetched,title:k+' · '+(x.error||(!x.fetched?'Collecting':'Last successful fetch'))}));
 if(tab==='Vessels'||tab==='Aircraft')list=(tab==='Vessels'?d.ships:d.aircraft).map(x=>({...x,title:[x.name,x.kind||x.area,x.id,x.lat.toFixed(3)+', '+x.lon.toFixed(3),(x.speed??'?')+' kt'].join(' · ')}));
 const q=$('input').value.toLowerCase();
 list=list.filter(x=>[x.title,x.remarks,x.role,x.description].join(' ').toLowerCase().includes(q));
 el(rows,'small',list.length+' records · '+(tab==='Vessels'?'Finnish coastal AIS, past 15 minutes':tab==='Aircraft'?'12 sampled regions, past 3 minutes':tab==='Transits'?'Delayed daily counts':'UTC'));
 for(const x of list){
  const n=el(rows,'article','');
  el(n,'small',[x.role,x.stale?'STALE':'',x.status&&!['active',x.period?.split(' · ')[0]].includes(x.status)?x.status+(x.by?' by '+x.by+' ('+x.basis+')':''):'',x.version>1?'v'+x.version:'',x.period,clock(x.at),x.end?'Window '+clock(x.start)+' to '+clock(x.end):''].filter(Boolean).join(' · '));
  el(n,x.url?'a':'div',x.title,x.url).style.display='block';
  if(x.remarks||x.description)el(n,'div',x.remarks||x.description);
  if(x.evidence)refs(n,x.ids,x.evidence);
 }
}
async function refresh(){
 try{
  data=await (await fetch('data')).json();const d=data,r=d.report;
  $('#dash').hidden=!d.dashboard;
  $('#time').textContent=clock(d.at)+' UTC · '+(d.model||'Rules only')+' · '+d.facts.length+' observations';
  $('#lead').textContent=r?(r.mode+' · '+clock(r.at)+' UTC\n'+r.summary):'First report runs after initial collection. You can review available sources now.';
  $('#refs').replaceChildren();refs($('#refs'),r?.ids,r?.evidence);
  $('#run').disabled=d.reviewing;$('#run').textContent=d.reviewing?'Reviewing…':'Run review';
  const managers=$('#managers'),open=[...managers.children].map(x=>x.open);managers.replaceChildren();
  d.managers.forEach(({name,workers},i)=>{
   const n=el(managers,'details','');n.open=open[i];el(n,'summary',name+' · '+workers.reduce((a,b)=>a+b.count,0));
   const report=r?.reports.find(x=>x.name===name);
   if(report){el(n,'p',report.mode+(report.held?', unchanged':'')+' · '+report.summary);if(report.failed)el(n,'small','AI unavailable: '+report.failed);if(report.rejected)el(n,'small','AI text rejected: '+report.rejected.join(', '));refs(n,report.ids,r.evidence)}
   for(const w of workers)el(n,'div',w.role+' · '+w.count)
  });
  if(r?.at!==history[0]?.at)history=await (await fetch('history')).json();
  const alerts=d.alerts.filter(a=>a.seenAt>since);
  if(notify&&alerts.length)new Notification('Meridian · '+alerts.length+' updates',{body:alerts[0].title});
  since=d.at;render()
 }catch{$('#time').textContent='Connection lost · showing previous observations'}
}
refresh();setInterval(refresh,15000);
