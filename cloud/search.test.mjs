import {test} from 'node:test';
import assert from 'node:assert/strict';
import {confirm,explain,openPage,plan,question,run} from './search.mjs';
import {addSearch} from './why.mjs';
import {articles,lookup,newsURL,terms} from '../hosted/web.mjs';
const now=Date.parse('2026-12-26T23:00Z'),art=(title,domain,seendate='20261221T120000Z')=>({title,domain,seendate,url:'https://'+domain+'/a',language:'English'}),body=l=>JSON.stringify({articles:l});
const oil=()=>({id:'prices:oil',kind:'prices',asof:'2026-12-22',title:'Oil and fuel prices jumped together',impact:62,track:'petroleum',causes:['Threat to Middle East supply or shipping','Low US stocks','A decision by oil producers or sanctions'].map(name=>({name,score:0,label:'Unlikely',for:[],against:[]}))});
const L=[art('Oil prices jump as Iran tensions threaten Hormuz supply','a.com'),art('Oil prices surge after Iran seizes tanker - Site','b.com'),art('Crude climbs amid Red Sea attacks','c.com'),art('Oil prices rise as US stockpiles fall sharply','d.com'),art('Oil prices rise','e.com'),art('Local bakery wins award after contest','f.com')];
test('searches look only at the time of the move and read the reason out of headlines',()=>{
 const q=question(oil(),now);assert.ok(q.to<=Date.parse('2026-12-24T00:00Z')&&q.from>=Date.parse('2026-12-14T00:00Z'),'news from after the move is not searched');assert.match(newsURL(q.q,q),/startdatetime=20261214/);
 const x=explain(articles(body(L)),oil(),q.must);assert.equal(x.causes[0].cause,'Threat to Middle East supply or shipping');assert.equal(x.causes[0].outlets,3);assert.equal(x.gave,4);assert.ok(x.causes.some(c=>c.cause==='Low US stocks'));
 const p=addSearch(oil(),{done:{'why:prices:oil:2026-12-22':{at:now,read:6,...x}}});assert.equal(p.causes[0].name,'Threat to Middle East supply or shipping');assert.equal(p.causes[0].label,'Possible','press reasons alone never reach likely');assert.match(p.searched.text,/4 matching headlines/);assert.match(question({id:'airports:Florida',kind:'airports'},now).q,/Florida/);assert.equal(question({id:'hazards:fire',kind:'hazards'},now),null);
});
test('major events are checked for other outlets and denials',()=>{
 const t='Russian drone enters Polish airspace: military',c=confirm(articles(body([art('Russian drone enters Polish airspace, military says','a.com'),art('Poland says Russian drone entered airspace','b.com'),art('Kremlin denies drone entered Polish airspace','c.com'),art('Polish football team wins','d.com')])),t);assert.ok(c.outlets>=2);assert.equal(c.denial.domain,'c.com');
});
test('our own index answers first, the wider search is left alone after failing, and closed sites are never opened',async()=>{
 const why={open:[oil()]},E=[1,2,3].map(i=>({id:'e'+i,title:'Russian drone enters Polish airspace again '+i,at:now-1e6,level:'Major',score:90,role:'World news'}));assert.equal(plan(why,E,{},now).length,3);
 const idx=articles(body(L)),index=(a,b)=>idx.filter(x=>x.at>=a&&x.at<=b);let asked=0;const far=async()=>{asked++;throw Error('timeout')},get=async u=>/robots/.test(u)?{status:200,ok:true,text:async()=>'User-agent: *\nAllow: /'}:{status:200,ok:true,url:u,headers:new Headers(),text:async()=>'<p>Oil prices jumped on Monday because tanker traffic through the strait slowed sharply.</p><p>Traders said they expected more trouble in the weeks ahead for buyers in Asia and Europe.</p>'};
 const r=await run({why,events:E,index,now,get,far});assert.equal(asked,1,'one failure stops further tries in the run');assert.ok(r.out.api.next>now+20*6e4);const w=Object.values(r.out.done).find(d=>d.kind==='why');assert.equal(w.causes[0].outlets,3);assert.match(w.causes[0].quote.quote,/because tanker traffic/);
 const again=await run({why,events:E,old:r.out,index,now:now+6e5,get,far});assert.equal(asked,1);assert.equal(again.log.length,1,'only the one still waiting is searched, nothing is repeated within the hour');
 const ok=await run({why,events:[],index:()=>[],now,get,far:async()=>({status:200,text:async()=>body(L)})});assert.equal(Object.values(ok.out.done)[0].wide,true);
 let hit=0;assert.equal(await openPage('https://www.bbc.co.uk/news/1','oil',async()=>{hit++}),null);assert.equal(hit,0);assert.equal(await openPage('https://x.com/a','oil',async()=>({status:200,ok:true,text:async()=>'User-agent: *\nDisallow: /'})),null);
});
import {add,backlog,keep,load,save} from './news.mjs';
import fs from 'node:fs';
import os from 'node:os';
test('the news index keeps useful headlines once a day each and drops old days',()=>{
 assert.ok(keep('Oil prices jump as Iran tensions threaten supply'));assert.ok(!keep('Quarterback leads team to playoffs after airline delay'));
 const at=Date.parse('2026-12-26T10:00Z'),r=(t,d,x=at)=>({t,d,u:'https://'+d+'/1',at:x}),s=add({},[r('Oil prices jump as Iran tensions rise','a.com'),r('Oil prices jump, as Iran tensions rise','b.com'),r('Copper mine strike halts output in Chile','c.com')]);assert.equal(s['2026-12-26'].length,2);assert.equal(s['2026-12-26'][0][4],2);
 const dir=fs.mkdtempSync(os.tmpdir()+'/n-');save(dir,[r('Oil prices jump as Iran tensions rise','a.com',at-20*864e5),r('Copper mine strike halts output in Chile','c.com')],now);assert.deepEqual(fs.readdirSync(dir+'/news'),['2026-12-26.json']);assert.equal(load(dir,at-1e6,now).length,1);assert.equal(load(dir,at+1e6,now).length,0);
 const st={},b=backlog(st,now);assert.ok(b.length>40&&b.length<80);b.splice(0,2);assert.equal(backlog(st,now).length,b.length);
});
test('a press reason for airport delays must be about delays at that same place',()=>{
 const p={id:'airports:Florida',kind:'airports',members:[{name:'Naples, Florida'}],causes:[{name:'Holiday travel peak'},{name:'Weather at the airports'}]},q=question(p,now),h=(title,domain)=>({title,domain,url:'https://'+domain+'/1',at:now});
 const x=explain([h('Hezbollah resumes sit-in protests after Christmas, Beirut flights canceled','a.com'),h('Florida airports get new lounges after Christmas rush','b.com'),h('Flights delayed in Miami as thunderstorms roll through','c.com')],p,q.must,q);
 assert.equal(x.read,1);assert.deepEqual(x.causes.map(c=>c.cause),['Weather at the airports']);assert.ok(!keep('M3.7 earthquake strikes near Santiago de Veraguas, Panama'));assert.ok(keep('M7.1 earthquake strikes near Lima, power grid down'));
});
test('chat search keeps only relevant results and says when it cannot look',async()=>{
 assert.deepEqual(terms('What happened with the Hormuz tanker?'),['hormuz','tanker']);const get=async u=>/githubusercontent/.test(u)?{ok:true,json:async()=>[['Iran seizes tanker near Hormuz strait','own.com','https://own.com/1',29700000,3]]}:/gdelt/.test(u)?{status:200,text:async()=>body([art('Hormuz tanker seized by Iran, crew safe','a.com'),art('Pizza prices rise in Rome this winter','b.com')])}:{json:async()=>({query:{pages:{1:{title:'Strait of Hormuz',extract:'A strait.',fullurl:'https://en.wikipedia.org/wiki/Strait_of_Hormuz'}}}})},r=await lookup('hormuz tanker',get);assert.equal(r.news[0].domain,'own.com');assert.ok(!r.news.some(n=>/Pizza/.test(n.title)));assert.equal(r.wiki.title,'Strait of Hormuz');
 const x=await lookup('hormuz tanker',async()=>{throw Error('blocked')});assert.match(x.note,/did not answer/);assert.equal(x.news.length,0);
});

import {marks} from '../hosted/ink.mjs';
import {priorities} from '../hosted/data.mjs';
test('emphasis keeps every word, marks each thing once and stays within limits',()=>{
 const t="Most likely a delay in Florida and Florida. The FAA expects this until Dec 26, 7:59 PM Pacific. It says: “Fog in Cuba”. This is the lead's own conclusion; no source says it outright.",m=marks(t);assert.equal(m.map(x=>x[1]).join(''),t);
 const of=k=>m.filter(x=>x[0]===k).map(x=>x[1]);assert.deepEqual(of('strong'),['Most likely','Florida','FAA']);assert.deepEqual(of('u'),['Dec 26, 7:59 PM Pacific']);assert.equal(of('em')[0],'“Fog in Cuba”');assert.equal(of('em').length,2);
 assert.ok(marks('1% 2% 3% 4% 5% 6% 7%').filter(x=>x[0]).length<=4);assert.deepEqual(marks('<b>x</b>'),[['','<b>x</b>']]);
});
test('a fresh major story passes an older one that scores a little higher',()=>{
 const n=Date.now(),r=(id,score,h)=>({id,title:id,posted:n-h*36e5,impact:{score,level:'Major',why:''}});assert.deepEqual(priorities([r('morning',95,16),r('now',91,1),r('small',30,0)],[],{open:[]},n).map(x=>x.id),['now','morning','small']);
});
