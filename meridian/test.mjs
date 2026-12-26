import {test} from 'node:test';
import assert from 'node:assert/strict';
import {detail,details,advisories,parseDayTime,transits,flights} from './feeds.mjs';
import {compile,trackId} from './reviewer.mjs';
import {runAgents} from './agents.mjs';
import {provider,parse} from './providers.mjs';
import {createDesk} from './service.mjs';
import {createServer,request as http} from 'node:http';
import {mkdtempSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {relate,observe,hypothesize,alertsFor,unsupported} from './track.mjs';
test('FAA remark boundaries and UTC rollover',()=>{
 assert.equal(detail('<PRE>REMARKS: SPECIAL OPERATIONS.\nROUTES: other</PRE>'),'SPECIAL OPERATIONS.');
 assert.equal(parseDayTime('2026-12-31','010200'),Date.parse('2027-01-01T02:00Z'));
});
test('missing count does not mean zero',()=>{
 assert.throws(()=>transits('date,portname,n_total,n_tanker\n2026/01/01,Suez Canal,12,'));
 assert.equal(flights({now:Date.now(),ac:[{lat:0,lon:0,flight:'ABC123',seen_pos:999}]},'Miami').length,0)
});
const DAY='2026-12-26',T=s=>Date.parse(DAY+'T'+s+':00Z');
const row=(n,title,at,extra={})=>({key:DAY+'-'+n,num:String(n).padStart(3,'0'),title,url:'https://www.fly.faa.gov/'+n,at:T(at),...extra});
const listing=rows=>'ATCSCC ADVISORIES FOR '+DAY+'<table>'+rows.map(([n,ce,t,at])=>`<tr><td><a href="/adv/adv_otherdis?adv_date=12262026&advn=${+n}">${n}</a></td><td>${ce}</td><td>12/26/2026</td><td>${t}</td><td>12/26/26 ${at}</td></tr>`).join('')+'</table>';
const mia='FCA RQD / NAME: FCA022:MIA_AND_SATS_VIA_DEEP_WATER / CONSTRAINED AREA: ZJX/ZMA / VALID: FCA ENTRY TIME FROM 260200 TO 270200';
const ns=(rows,now=T('14:00'))=>({sources:{faa:{fetched:now,period:120000,value:rows}},history:{},reports:[],watch:{},alerts:[]});
test('reissues, proposals and cancellations are matched without merging unrelated notices',()=>{
 const rows=advisories(listing([
  ['006','DCC','ROUTE RMD /FL / NAME: PHLYER_SOUTH_PARTIAL / CONSTRAINED AREA: ZNY/ZDC / VALID: ETD 261100 TO 261700','00:09'],
  ['008','DCC','ROUTE RQD /FL / NAME: PHLYER_SOUTH_PARTIAL / CONSTRAINED AREA: ZNY/ZDC / VALID: ETD 261100 TO 261700','00:11'],
  ['018','DCC',mia.replace('FCA022:MIA_AND_SATS_VIA_DEEP_WATER','FCA020:MIA_VIA_MOGAE'),'00:18'],
  ['019','DCC',mia,'00:20'],
  ['044','FCAPV2','CDM PROPOSED AIRSPACE FLOW PROGRAM','10:53'],['048','FCAPV2','CDM AIRSPACE FLOW PROGRAM','11:08'],
  ['049','FCAPV3','CDM AIRSPACE FLOW PROGRAM','11:10'],
  ['081','SFO/ZOA','CDM GROUND DELAY PROGRAM','13:39'],['082','SFO/ZOA','CDM PROPOSED GROUND DELAY PROGRAM','13:48'],
  ['090','SFO/ZOA','CDM GROUND DELAY PROGRAM CNX','15:00']]),DAY);
 assert.equal(rows.find(x=>x.num==='081').element,'SFO');assert.equal(rows.find(x=>x.num==='019').element,undefined);
 const m=relate(rows),s=n=>m.get(DAY+'-'+n);
 assert.equal(s(6).state,'superseded');assert.equal(s(6).by,DAY+'-8');assert.equal(s(6).basis,'same name');
 assert.equal(s(18).state,'active');assert.equal(s(19).state,'active');
 assert.equal(s(44).state,'superseded');assert.equal(s(48).state,'active');assert.equal(s(49).state,'active');
 assert.equal(relate(rows.filter(x=>x.num!=='090')).get(DAY+'-81').state,'active','a proposal does not displace an active program');
 assert.equal(s(81).state,'cancelled');assert.equal(s(90).state,'cancellation');
 const e=relate([row(19,mia,'00:20'),row(95,'INFORMATIONAL','05:00',{remarks:'THIS CANCELS ADVZY 019.'})]);
 assert.equal(e.get(DAY+'-19').state,'cancelled');assert.equal(e.get(DAY+'-19').basis,'explicit');
});
test('program notice details carry window and reason',()=>{
 const d=details('<pre>CTL ELEMENT: SFO\nMAXIMUM DELAY: 165\nAVERAGE DELAY: 62\nIMPACTING CONDITION: WEATHER / WIND\nCOMMENTS:\nEFFECTIVE TIME: 261337-270659\n</pre>',DAY);
 assert.match(d.remarks,/WEATHER \/ WIND.*62.*165/);assert.equal(d.from,T('13:37'));assert.equal(d.until,Date.parse('2026-12-27T06:59Z'));
});
test('2026-12-26 #019 regression: no destination or intent beyond the notice',()=>{
 const f=[{title:mia,remarks:'INTERNATIONAL ARRIVALS TO MIAMI AREA. IMPLEMENTED DUE TO SPECIAL OPERATIONS.',asOf:'2026-12-26T00:20:00.000Z'}];
 assert.deepEqual(unsupported('Advisory 019 requires routes for arrivals to Miami from 0200 due to special operations.',f,{extra:'019'}),[]);
 assert.ok(unsupported('Traffic is being kept away from Cuba.',f).includes('place Cuba'));
 assert.ok(unsupported('Miami arrivals rerouted for military activity, 45 flights affected.',f).length>=2);
});
test('FAA copies are one publisher and do not raise priority',()=>{
 const now=T('14:00'),s=ns([row(19,mia,'13:20',{end:T('20:00'),remarks:'SPECIAL OPERATIONS'})],now);
 s.sources.nas={fetched:now,period:120000,value:[{airport:'MIA',reason:'volume',avg:'30 minutes',at:now}]};
 let l=compile(s,now).links[0];assert.equal(l.publishers,1);assert.equal(l.priority,1);assert.match(l.text,/not corroboration/);
 s.sources.world={fetched:now,period:600000,value:[{title:'Miami airport delays',at:now,url:'https://x/1'},{title:'Miami older story',at:now-1000,url:'https://x/2'}]};
 l=compile(s,now).links[0];assert.equal(l.publishers,3-1);assert.equal(l.priority,3);
});
test('versions, hypotheses and alerts persist and react only to real changes',()=>{
 let now=T('10:00');const r=row(19,mia,'09:20',{end:T('20:00'),remarks:undefined}),s=ns([r],now);r.title=mia+' SPECIAL OPERATIONS';
 const step=(ms=900000)=>{now+=ms;for(const x of Object.values(s.sources))if(!x.error)x.fetched=now;const v=compile(s,now);observe(s,v.facts,now);return [v,alertsFor(s,v.facts,now),hypothesize(s,v,now)]};
 let [,a,h]=step();assert.equal(a.length,1);assert.equal(a[0].change,'New');assert.equal(h[0].status,'single publisher');
 r.remarks='CHECK LIST';[,a,h]=step();assert.equal(a.length,0,'late remarks are not a second alert');assert.equal(h[0].cycles,2);assert.equal(s.versions['FAA-'+r.key].n,2);
 s.sources.faa.error='HTTP 500';s.sources.faa.value=[];[,,h]=step();assert.equal(h[0].status,'source unavailable');
 s.sources.faa.error=null;s.sources.faa.value=[r,row(30,mia+' CNX','10:40',{end:T('20:00')})];
 [,a,h]=step();assert.deepEqual(a.map(x=>x.change),['Cancelled']);assert.equal(h[0].status,'cancelled');
 [,a]=step();assert.equal(a.length,0);JSON.parse(JSON.stringify(s));
});
const fake=(fn,id='claude')=>({id,ready:true,parallel:2,name:t=>id+'-'+t,ask:fn});
const world=now=>{const s=ns([row(19,mia,'13:20',{end:T('20:00')})],now);
 s.sources.WCESTUS1={fetched:now,period:3600000,value:{name:'Commercial crude',day:DAY,kb:5000,delta:10}};
 s.sources.world={fetched:now,period:600000,value:[{title:'Panama canal closure reported',at:now,url:'https://x/1'}]};s.tracks=['Panama'];return s};
test('lead assigns one manager per track and each manager sees only its own evidence',async()=>{
 const now=T('14:00'),v=compile(world(now),now),seen=[];
 const ai=fake(async(sys,input,schema,tier)=>{
  if(input.tracks)return {assign:[{track:'airspace',focus:'Is the required route still in force?'},{track:'made-up',focus:''},{track:'petroleum',focus:'Why is Cuba avoided?'}]};
  seen.push([tier,sys.match(/manager for "(.+?)"/)?.[1],input.evidence.map(e=>e.id)]);return {summary:'A report is available.',ids:[input.evidence[0].id]}});
 const usage={calls:0,limit:80},r=await runAgents(v,{ai,usage}),by=Object.fromEntries(r.reports.map(x=>[x.id,x]));
 assert.equal(r.dispatch.by,'AI');assert.equal(by.airspace.focus,'Is the required route still in force?');assert.equal(by.petroleum.focus,undefined,'unsupported focus is dropped');
 assert.ok(!r.dispatch.assign.some(a=>a.track==='made-up'));
 assert.deepEqual(seen.find(x=>x[1]==='Airspace notices')[2],['FAA-'+DAY+'-19']);assert.ok(seen.find(x=>x[1]==='US petroleum')[2].every(id=>id==='WCESTUS1'));
 assert.equal(by[trackId('Panama')].name,'Panama');assert.ok(by.policy.skipped);assert.equal(seen.at(-1)[0],'lead');assert.equal(usage.calls,4);
 const again=await runAgents(v,{ai,usage,previous:r});assert.equal(again.calls,0,'unchanged evidence costs nothing');assert.equal(again.mode,'AI');
 const swapped=await runAgents(v,{ai:{...ai,id:'gpt'},usage,previous:again});assert.ok(swapped.calls>0,'switching provider re-reads');assert.equal(swapped.provider,'gpt');
});
test('unsupported text is retried once, failures and the call limit fall back to rules',async()=>{
 const now=T('14:00'),v=compile(ns([row(19,mia,'13:20',{end:T('20:00')})],now),now);
 const bad=await runAgents(v,{ai:fake(async(s,i)=>({summary:'Flights avoid Cuba.',ids:[i.evidence[0].id]}))});
 assert.equal(bad.calls,4);assert.equal(bad.mode,'Rules');assert.ok(bad.reports[0].rejected.includes('place Cuba'));
 const ids=await runAgents(v,{ai:fake(async()=>({summary:'Fine.',ids:['unknown']}))});assert.equal(ids.reports[0].mode,'Rules');assert.match(ids.reports[0].failed,/evidence/);
 const fixed=await runAgents(v,{ai:fake(async(s,i)=>({summary:i.rejected?'A required route is in force.':'Flights avoid Cuba.',ids:[i.evidence[0].id]}))});assert.equal(fixed.reports[0].mode,'AI');
 const capped=await runAgents(v,{ai:fake(async()=>{throw Error('should not run')}),usage:{calls:5,limit:5}});assert.match(capped.reports[0].failed,/limit/);
});
test('Claude, GPT and Ollama answer through the same interface',async()=>{
 const want={summary:'x',ids:['a']},old={...process.env};process.env.ANTHROPIC_API_KEY='ka';process.env.OPENAI_API_KEY='ko';
 const calls=[],reply=body=>async(url,o)=>{calls.push([url,o.headers,JSON.parse(o.body)]);return Response.json(body)};
 try{
  const t=JSON.stringify(want);
  assert.deepEqual(await provider('claude',{cliReady:()=>false,request:reply({content:[{type:'text',text:t}]})}).ask('s',{},{},'manager'),want);
  assert.deepEqual(await provider('gpt',{request:reply({output:[{type:'reasoning'},{type:'message',content:[{type:'output_text',text:t}]}]})}).ask('s',{},{},'lead'),want);
  assert.deepEqual(await provider('ollama',{ollamaModel:'m',request:reply({message:{content:t}})}).ask('s',{},{},'lead'),want);
  assert.deepEqual(await provider('claude',{cliReady:()=>true,runPlan:async()=>'```json\n'+t+'\n```'}).ask('s',{},{},'lead'),want);
  assert.equal(calls[0][1]['x-api-key'],'ka');assert.equal(calls[1][1].Authorization,'Bearer ko');assert.equal(calls[1][2].text.format.strict,true);
  delete process.env.OPENAI_API_KEY;assert.equal(provider('gpt').ready,false);
 }finally{for(const k of ['ANTHROPIC_API_KEY','OPENAI_API_KEY'])if(old[k]===undefined)delete process.env[k];else process.env[k]=old[k]}
});
test('phone access needs the pairing key, a local host name and a same-origin write',async()=>{
 const desk=createDesk({enabled:false,phone:true,dir:mkdtempSync(tmpdir()+'/meridian-')}),server=createServer((q,s)=>desk.handle(q,s));await new Promise(r=>server.listen(0,'127.0.0.1',r));
 const go=(path,headers={},method='GET',body)=>new Promise((ok,no)=>{const q=http({port:server.address().port,host:'127.0.0.1',path,method,headers},s=>{let b='';s.on('data',c=>b+=c).on('end',()=>ok({code:s.statusCode,headers:s.headers,body:b}))});q.on('error',no);q.end(body)});
 const lan={host:'192.168.1.20:8787'};
 try{
  assert.equal((await go('/desk/data',{host:'evil.example'})).code,403);
  assert.equal((await go('/desk/data',lan)).code,401);assert.equal((await go('/desk/data',{host:'pc.tail1.ts.net'})).code,401,'a proxy on this computer still needs the key');
  assert.equal((await go('/desk/pair?k=wrong',lan)).code,401);
  const paired=await go('/desk/pair?k='+desk.key,lan);assert.equal(paired.code,302);
  const cookie=paired.headers['set-cookie'][0].split(';')[0],me={...lan,cookie};assert.equal((await go('/desk/data',me)).code,200);
  const w={...me,'x-meridian':'1'},add=JSON.stringify({name:'Hormuz<script>'});
  assert.equal((await go('/desk/track',{...w,origin:'http://evil.example'},'POST',add)).code,405);
  const r=await go('/desk/track',{...w,origin:'http://'+lan.host},'POST',add);assert.deepEqual(JSON.parse(r.body),['Hormuzscript']);
  assert.ok(!(await go('/desk/data',me)).body.includes(desk.key));
 }finally{server.close();desk.close()}
});
test('live title format, FAA misspelling and routine altitude restrictions',()=>{
 const rows=advisories(listing([
  ['070','DCC','ATCSCC ADVZY 070 DCC 12/26/26 ROUTE RQD /FL NAME: MCO_ESCAPE CONSTRAINED AREA: ZJX VALID: ETD 261400 TO 261800','12:38'],
  ['081','SFO/ZOA','ATCSCC ADVZY 081 SFO/ZOA 12/26/26 CDM GROUND DELAY PROGRAM','13:39'],
  ['104','DCC','ATCSCC ADVZY 104 DCC 12/26/26 ROUTE RQD /FL NAME: MCO_ESCAPE CONSTRAINED AREA: ZJX VALID: ETD 261400 TO 262200','16:49']]),DAY);
 assert.equal(rows[0].title,'ROUTE RQD /FL / NAME: MCO_ESCAPE / CONSTRAINED AREA: ZJX / VALID: ETD 261400 TO 261800');assert.equal(rows[0].start,T('14:00'));assert.equal(rows[1].element,'SFO');assert.equal(rows[1].title,'CDM GROUND DELAY PROGRAM');
 rows[2].remarks='REPLACES ADZY 070. EXTENDS TIME. FLIGHT CREWS MUST COMPLY WITH ALL ALTITUDE RESTRICTIONS.';
 const m=relate(rows).get(DAY+'-70');assert.equal(m.state,'superseded');
 rows[2].title=rows[2].title.replace('MCO_ESCAPE','OTHER');assert.equal(relate(rows).get(DAY+'-70').basis,'explicit');
 assert.equal(compile(ns(rows,T('17:00')),T('17:00')).facts.find(f=>f.id.endsWith('-104')).priority,1);
});
