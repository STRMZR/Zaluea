import test from 'node:test';import assert from 'node:assert/strict';
import {reviews} from '../hosted/data.mjs';
import {checked,material,others,stamp,trim,write} from './write.mjs';
const now=Date.now(),H=36e5,r=(id,o={})=>({id,track:'vessels',role:'Shipping coverage',title:'Oil tanker hit by drone off Yemen, crew safe',text:'Reported by 2 outlets.',remarks:'',url:'https://a.com/'+id,posted:now-H,releasedAt:now-H,at:now,level:'important',impact:{score:80,level:'Major',why:'Attack on shipping.'},...o}),view=reports=>({reports,pins:[],why:{open:[]},ties:[]});
const good={review:'A drone hit an oil tanker off Yemen and the crew is safe. Ships carry oil past there.',unknown:'The release does not name the ship.',brief:'A drone hit an oil tanker off Yemen. The crew is safe, and no other report is linked to it yet.',watch:'Look for the name of the ship.'};
test('every release is reviewed by the model once, biggest first, and again only when it changes',async()=>{
 const seen=[],ai={ask:async(s,i)=>{seen.push(s.slice(0,20)+i.split('\n')[0]);return good}},a=r('a'),b=r('b',{title:'Small port closes for the weekend in Yemen',impact:{score:10,level:'Minor',why:''}});
 const n=await write({view:view([b,a]),notes:{},ai});assert.equal(n.done,2);assert.match(seen[0],/Oil tanker/);assert.equal(n.byId.a.text,good.review);assert.equal(n.lead.text,good.brief);
 const again=await write({view:view([b,a]),notes:n,ai:{ask(){throw Error('must not be called')}}});assert.equal(again.done,0);assert.equal(again.byId.a.text,good.review);
 assert.equal(trim('A drone hit a tanker. No other outlets or details are available. The crew is safe.'),'A drone hit a tanker. The crew is safe.');
 assert.notEqual(stamp(a),stamp({...a,title:'Oil tanker sinks off Yemen'}));
});
test('invented facts are sent back once, then dropped, and running out of time keeps the rest for later',async()=>{
 let calls=0;const lie={review:'A drone hit an oil tanker and 14 sailors died near Portugal, a military operation.',unknown:'Nothing else is known here.',brief:'',watch:''},ai={ask:async(s,i)=>{calls++;if(calls===2)assert.match(i,/material does not say/);return lie}};
 const n=await write({view:view([r('a')]),notes:{},ai});assert.equal(n.rejected,1);assert.equal(n.byId.a.text,undefined);
 const puff={...good,review:'A drone hit an oil tanker off Yemen, a significant escalation of tensions in the area.'},p=await write({view:view([r('a')]),notes:{},ai:{ask:async()=>puff}});assert.equal(p.byId.a.text,undefined,'judgements of its own are refused too');
 const late=await write({view:view([r('a')]),notes:{},ai,deadline:0});assert.equal(late.left,1);assert.equal(late.lead,null,'a briefing that fails the check is not shown');
 const slow=await write({view:view([r('a')]),notes:{},ai:{ask:async()=>good},deadline:0});assert.equal(slow.lead.text,good.brief,'the lead still writes when the managers ran out of time');assert.equal(late.byId.a,undefined);
});
test('a manager sees the source text and other outlets on the same event only',()=>{
 const rows=[{title:'Drone hits oil tanker off Yemen, UKMTO says',domain:'b.com'},{title:'Oil tanker hit by drone off Libya, crew safe',domain:'c.com'},{title:'Football scores',domain:'d.com'}],o=others(r('a'),rows);assert.deepEqual(o.map(x=>x.domain),['b.com']);
 const m=material(r('a'),['The ship was heading north.'],o);assert.match(m,/b\.com/);assert.match(m,/Full article:\nThe ship was heading north/);
});
test('the app shows only complete, recent reviews',()=>{
 const r=reviews({model:'Q',at:now,byId:{a:{text:'Fine.',unknown:'When.',at:now,read:'article'},b:{rejected:['x'],at:now},c:{text:5,at:now},d:{text:'From the future',at:now+9e6}},lead:{text:'Old',at:now-4*H}});
 assert.deepEqual([...r.byId.keys()],['a']);assert.equal(r.byId.get('a').read,true);assert.equal(r.lead,null);assert.equal(reviews(null).byId.size,0);
});
test('the word for a people is fine when the source names the country, another country is not',async()=>{
 const ask=t=>checked({ask:async()=>({review:t})},'','Headline: Iran says two oil tankers caught fire',['review']);
 assert.ok((await ask('Two oil tankers caught fire, according to Iranian officials there.')).review);assert.ok((await ask('Two oil tankers caught fire, according to Turkish officials there.')).rejected);
});
test('one bad sentence is dropped and the rest is kept',async()=>{
 let n=0;const o=await checked({ask:async()=>{n++;return {review:'Two oil tankers caught fire near Iran after hitting a mine. This may raise 40 new questions.'}}},'','Headline: Iran says two oil tankers caught fire after hitting a mine',['review']);assert.equal(n,1);assert.equal(o.review,'Two oil tankers caught fire near Iran after hitting a mine.');assert.ok(o.cut.length);
});
test('the top story always opens the briefing',async()=>{
 const ai={ask:async s=>s.startsWith('You are the lead')?{brief:'The attack could threaten 900 ships. The crew is safe off Yemen, and no other report about an oil tanker is linked to this one yet.',watch:'Look for the name of the ship.'}:good},n=await write({view:view([r('a')]),notes:{},ai});
 assert.equal(n.lead.text,'A drone hit an oil tanker off Yemen and the crew is safe. The crew is safe off Yemen, and no other report about an oil tanker is linked to this one yet.');
 const none=await write({view:view([r('a')]),notes:{},ai:{ask:async s=>s.startsWith('You are the lead')?{brief:'900 ships.',watch:''}:good}});assert.equal(none.lead.text,'A drone hit an oil tanker off Yemen and the crew is safe.','a failed briefing falls back to checked reviews');
});
