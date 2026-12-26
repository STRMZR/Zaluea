import {test} from 'node:test';
import assert from 'node:assert/strict';
import {newReleases} from './collect.mjs';
import {reviewRelease,page} from './review.mjs';
const now=Date.now(),fact=(id,o={})=>({id,role:'FAA routing',title:'Notice '+id,at:now-1000,priority:1,url:'https://x.gov/'+id,...o});
test('each new release queues once, changes queue again, old ones set the baseline',()=>{
 const s={};assert.deepEqual(newReleases(s,[fact('A'),fact('OLD',{at:now-864e5}),fact('S',{stale:true}),fact('F',{role:'Flight samples'})],now).map(x=>x.id),['A']);
 assert.equal(newReleases(s,[fact('A'),fact('OLD',{at:now-864e5})],now).length,0);
 const again=newReleases(s,[fact('A',{remarks:'changed'}),fact('B')],now);assert.deepEqual(again.map(x=>x.kind),['Updated','New']);assert.equal(again[0].track,'airspace');
 assert.equal(newReleases(s,[fact('B',{status:'superseded'})],now).length,0);
 const p=[1,2,3].map(i=>fact('P'+i,{role:'Tanker transits',title:'Passage '+i}));assert.equal(newReleases(s,p,now).length,1);
});
test('manager reviews one release, lead combines others, unsupported wording never gets through',async()=>{
 const rel=(id,track,title,priority)=>({id,track,role:'x',kind:'New',title,remarks:'',priority,releasedAt:now,seenAt:now,url:'https://x.gov/'+id}),calls=[];
 const ai={id:'claude',ask:async(s,i,sch,tier)=>{calls.push(tier);return tier==='manager'?{report:'Miami arrivals have a required route.',level:'routine'}:{brief:'Miami arrivals have a required route. Storms are also reported near Miami. They share a place only.',related:['W','made-up']}}};
 const storm={...rel('W','hazards','Storms near Miami',1),report:'Storms near Miami.',at:now};
 const r=await reviewRelease(rel('A','airspace','Required route for Miami arrivals',3),[storm],ai,()=>{});
 assert.deepEqual(calls,['manager','lead']);assert.equal(r.level,'important','code overrides a routine label on a high-priority release');assert.deepEqual(r.related,['W']);
 const quiet=await reviewRelease(rel('B','airspace','Required route for Miami arrivals',1),[],ai,()=>{});assert.equal(quiet.brief,undefined);
 const bad=await reviewRelease(rel('C','airspace','Required route for Miami arrivals',1),[],{id:'gpt',ask:async()=>({report:'Traffic avoids Cuba.',level:'routine'})},()=>{});
 assert.equal(bad.mode,'Source text');assert.ok(!bad.report.includes('Cuba'));
 const md=page([{...r,brief:'<img src=x> [a](javascript:1)'},storm],{at:now,health:{faa:{},nas:{error:'HTTP 403'}}},'',0);assert.ok(!/[^\\]<img|[^\\]\[a/.test(md));assert.match(md,/1 of 2 sources/);
});
