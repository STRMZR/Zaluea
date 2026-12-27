import test from 'node:test';import assert from 'node:assert/strict';
import {discuss,due,plain,search,table,tradeDesk} from './think.mjs';import {thoughts} from '../hosted/data-thoughts.mjs';
const now=Date.now(),H=36e5,E=[{n:1,id:'a',desk:'shipping',url:'https://a.com/1',title:'Iran says two oil tankers hit a mine near Hormuz',t:'Iran says two oil tankers hit a mine near Hormuz (first reported Dec 27)'},{n:2,id:'price:BRENT',desk:'energy',title:'Brent',t:'Price. Brent 93 dollars on Dec 22, 5 days +11.7%'}];
const team=over=>{const seen=[];return {seen,ai:{room:sys=>({close(){seen.push('closed')},ask:async(q,schema)=>{const k=Object.keys(schema.properties);seen.push(k[0]);const base={question:'Did the Hormuz mines move the Brent price?',why:'Oil is sold worldwide.',about:[1,2],tasks:[{desk:'shipping',ask:'When were the tankers hit?'},{desk:'energy',ask:'Do the dates fit?'}],answer:'The Brent price stops on Dec 22, before the tankers hit a mine. I infer the mine did not move it.',evidence:[1],confidence:'high',objection:'Earlier mines near Hormuz are not on the table.',desk:'energy',ask:'Was there an earlier one?',changed:'partly',conclusion:'No, the price move came before the tankers hit a mine. I infer that something earlier moved Brent.',status:'established',because:[2,1],effect:'Buyers of Brent are affected.',watch:'New prices after Dec 27.',...over};return Object.fromEntries(k.map(x=>[x,base[x]]))}})}}};
test('the lead asks, managers answer, the skeptic objects and the lead concludes, all in one room',async()=>{
 const {ai,seen}=team(),t=await discuss({E,rows:[{title:'Tankers hit mine near Hormuz, shipping halted',domain:'b.com',url:'https://b.com',at:now-H}],ai});
 assert.deepEqual(t.turns.map(x=>x.kind),['ask','answer','ask','answer','challenge','reply']);assert.equal(t.turns[4].from,'skeptic');assert.equal(t.status,'likely','an inference is never called established');assert.deepEqual(t.used.map(u=>u.id),['price:BRENT','a']);assert.ok(!t.used[0].url);assert.equal(seen.at(-1),'closed');
 const v=thoughts({at:now,talks:[t],desk:null});assert.equal(v.talks[0].turns.length,6);assert.equal(thoughts({talks:[{question:'x'}]}).talks.length,0);
});
test('invented facts never reach a discussion',async()=>{
 const {ai}=team({answer:'The Brent price stops on Dec 22. A secret military operation in Portugal sank 14 ships.'}),t=await discuss({E,rows:[],ai});assert.ok(t.turns.filter(x=>x.kind==='answer').every(x=>x.text==='The Brent price stops on Dec 22.'));
 assert.equal(await discuss({E,rows:[],ai:team({conclusion:'It was 900 ships in Portugal.'}).ai}),null);
 assert.equal(plain('See the evidence [2] here (Evidence [1], [2]).',E),'See the report “Brent” here.');
});
const ds=[];for(let d=now-200*864e5;ds.length<130;d+=864e5){const x=new Date(d);if(x.getUTCDay()%6)ds.push(x.toISOString().slice(0,10))}
const S=Object.fromEntries(['WTI','BRENT','DIESEL','JET','USD'].map((k,j)=>[k,Object.fromEntries(ds.map((d,i)=>[d,100*Math.exp(.01*Math.sin(i*1.7+j)+.0005*i)]))])),last=ds.at(-1);
const shift=S=>{const gap=Math.floor((now-Date.parse(last))/864e5)-1;return Object.fromEntries(Object.entries(S).map(([k,v])=>[k,Object.fromEntries(Object.entries(v).map(([d,x])=>[new Date(Date.parse(d)+gap*864e5).toISOString().slice(0,10),x]))]))},prices=shift(S);
const idea={market:'BRENT',direction:'up',kind:'follow',reason:'Tankers were hit near Hormuz, so buyers may pay more for safe supply.',against:'It is old.',priced:'partly',confidence:8,days:7,wrong_if:'Ships sail again.',evidence:[1]};
const desk=(ideas,risk='take',positions=[],old=null)=>tradeDesk({old,S:prices,market:null,state:{sources:{}},reports:[],pins:[],E,talks:[],ai:{room:()=>({close(){},ask:async(q,s)=>s.properties.verdict?{verdict:risk,reason:'The dates and the related markets were checked.'}:{view:'Oil hinges on Hormuz.',ideas,positions}})}});
test('the AI trader proposes, the risk manager can stop it, and fixed limits always apply',async()=>{
 const a=await desk([idea]);assert.equal(a.book.orders.length,1);assert.ok(a.book.orders[0].size<=2500);assert.equal(a.desk.waiting.length,1);assert.equal(a.desk.log[0].no,'');
 const half=await desk([idea],'half');assert.ok(half.book.orders[0].size<a.book.orders[0].size);
 const b=await desk([idea],'reject');assert.equal(b.book.orders.length,0);assert.match(b.desk.log[0].no,/checked/);assert.equal(b.book.calls.length,1,'a rejected idea is still scored later');
 assert.match((await desk([{...idea,confidence:5}])).desk.log[0].no,/only 5/);assert.match((await desk([{...idea,evidence:[]}])).desk.log[0].no,/no news/);
 const twice=await desk([idea],'take',[],a.book);assert.equal(twice.book.orders.length,1);assert.match(twice.desk.log[0].no,/already a position/);
 const shut=await desk([],'take',[{market:'BRENT',action:'close',reason:'Ships sail again near Hormuz.'}],a.book);assert.ok(shut.book.orders[0].cancel);assert.equal(shut.desk.waiting.length,0);
});
test('a session starts on new evidence, a quiet hour or new prices, not on every run',()=>{
 const v=at=>({reports:[{at,impact:{level:'Major'}}],pins:[]}),b={at:now-H,stamp:due(v(0),{},prices,now).stamp};
 assert.equal(due(v(now-60e3),{talks:[{at:now-5*6e4}],book:b},prices,now).talk,false);assert.equal(due(v(now-60e3),{talks:[{at:now-40*6e4}],book:b},prices,now).talk,true);assert.equal(due(v(now-3*H),{talks:[{at:now-30*6e4}],book:b},prices,now).talk,false);
 assert.equal(due(v(0),{talks:[],book:b},prices,now).trade,false);assert.equal(due(v(0),{talks:[],book:{...b,stamp:'x'}},prices,now).trade,true);
 assert.deepEqual(search('Who laid mines near Hormuz for tankers?',[{title:'Tankers hit mines near Hormuz',at:2,domain:'x'},{title:'Football results',at:3,domain:'y'}]).map(r=>r.domain),['x']);
});
