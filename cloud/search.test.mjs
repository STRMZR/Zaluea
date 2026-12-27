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
 const p=addSearch(oil(),{done:{'why:prices:oil:2026-12-22':{at:now,read:6,...x}}});assert.equal(p.causes[0].name,'Threat to Middle East supply or shipping');assert.equal(p.causes[0].label,'Possible','press reasons alone never reach likely');assert.match(p.searched.text,/5 articles/);assert.match(question({id:'airports:Florida',kind:'airports'},now).q,/Florida/);assert.equal(question({id:'hazards:fire',kind:'hazards'},now),null);
});
test('major events are checked for other outlets and denials',()=>{
 const t='Russian drone enters Polish airspace: military',c=confirm(articles(body([art('Russian drone enters Polish airspace, military says','a.com'),art('Poland says Russian drone entered airspace','b.com'),art('Kremlin denies drone entered Polish airspace','c.com'),art('Polish football team wins','d.com')])),t);assert.ok(c.outlets>=2);assert.equal(c.denial.domain,'c.com');
});
test('search is paced, capped, retried later and never opens closed sites',async()=>{
 const why={open:[oil()]},E=[1,2,3].map(i=>({id:'e'+i,title:'Russian drone enters Polish airspace again '+i,at:now-1e6,level:'Major',score:90,role:'World news'})),j=plan(why,E,{},now);assert.equal(j.length,2);assert.equal(plan(why,[],{[j.find(x=>x.kind==='why').id]:{tried:now-1e6,at:now}},now).length,0);
 const seen=[],waits=[],get=async u=>{seen.push(u);if(/gdelt/.test(u))return {status:200,ok:true,text:async()=>body(L)};if(/robots/.test(u))return {status:200,ok:true,text:async()=>'User-agent: *\nAllow: /'};return {status:200,ok:true,url:u,headers:new Headers(),text:async()=>'<p>'+'Oil prices jumped on Monday because tanker traffic through the strait slowed sharply.'+'</p><p>Traders said they expected more trouble in the weeks ahead for buyers in Asia and Europe.</p>'}};
 const r=await run({why,events:E,now,get,wait:async ms=>waits.push(ms)});assert.ok(waits.includes(7000));const w=Object.values(r.out.done).find(d=>d.kind==='why');assert.match(w.causes[0].quote.quote,/because tanker traffic/);
 const bad=await run({why,events:[],now,get:async()=>({status:429,ok:false,text:async()=>'Please limit requests to one every 5 seconds'}),wait:async()=>{}}),d=Object.values(bad.out.done)[0];assert.match(d.error,/slow down/);assert.equal(plan(why,[],bad.out.done,now+6e4).length,0);assert.equal(plan(why,[],bad.out.done,now+5*36e5).length,1);
 let hit=0;assert.equal(await openPage('https://www.bbc.co.uk/news/1','oil',async()=>{hit++}),null);assert.equal(hit,0);assert.equal(await openPage('https://x.com/a','oil',async()=>({status:200,ok:true,text:async()=>'User-agent: *\nDisallow: /'})),null);
});
test('chat search keeps only relevant results and says when it cannot look',async()=>{
 assert.deepEqual(terms('What happened with the Hormuz tanker?'),['hormuz','tanker']);const get=async u=>/gdelt/.test(u)?{status:200,text:async()=>body([art('Hormuz tanker seized by Iran, crew safe','a.com'),art('Pizza prices rise in Rome this winter','b.com')])}:{json:async()=>({query:{pages:{1:{title:'Strait of Hormuz',extract:'A strait.',fullurl:'https://en.wikipedia.org/wiki/Strait_of_Hormuz'}}}})},r=await lookup('hormuz tanker',get);assert.equal(r.news.length,1);assert.equal(r.wiki.title,'Strait of Hormuz');
 const x=await lookup('hormuz tanker',async()=>{throw Error('blocked')});assert.match(x.note,/did not answer/);assert.equal(x.news.length,0);
});
