import {test} from 'node:test';
import assert from 'node:assert/strict';
import {detail,parseDayTime,transits,flights} from './feeds.mjs';
import {compile,review,localModel} from './reviewer.mjs';
test('FAA remark boundaries and UTC rollover',()=>{
 assert.equal(detail('<PRE>REMARKS: SPECIAL OPERATIONS.\nROUTES: other</PRE>'),'SPECIAL OPERATIONS.');
 assert.equal(parseDayTime('2026-12-31','010200'),Date.parse('2027-01-01T02:00Z'));
});
test('missing count does not mean zero',()=>{
 assert.throws(()=>transits('date,portname,n_total,n_tanker\n2026/01/01,Suez Canal,12,'));
 assert.equal(flights({now:Date.now(),ac:[{lat:0,lon:0,flight:'ABC123',seen_pos:999}]},'Miami').length,0)
});
test('five managers and lead use evidence',async()=>{
 const now=Date.now(),sources={};
 for(const key of ['faa','shipping','WCESTUS1','storms','policy']){
 const row={title:'Miami closure',at:now,day:new Date().toISOString().slice(0,10),name:'Commercial crude',delta:1,kb:5000,key:'1'};
 sources[key]={fetched:now,period:60000,value:key==='WCESTUS1'?row:[row]};
 }
 const view=compile({sources,history:{}},now);let n=0;
 const r=await review(view,null,'stub',async(role,input,ids)=>{n++;return {summary:role,ids:[...ids]}});
 assert.equal(n,6);assert.equal(r.mode,'AI');assert.ok(view.links.length);
 await assert.rejects(localModel('test',{},new Set(),'stub',async()=>Response.json({message:{content:'{"summary":"x","ids":["unknown"]}'}})));
});
