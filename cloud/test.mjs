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

import {snapshot,eligible,safeURL} from '../hosted/data.mjs';
test('phone maps current reports, links and conversation, filters changed or expired rows',()=>{
 const a={id:'a',track:'airspace',title:'Route',releasedAt:now-1000,at:now,level:'important',report:'Route required',brief:'Airport brief',related:['b'],talk:[{q:'Check?',a:'Checked',at:now,ref:'b'}]};
 const b={id:'b',track:'hazards',title:'Storm',releasedAt:now-3000,at:now-500,report:'Storm report',level:'routine'};
 const page=items=>snapshot({at:now,items},[a,b,b],now);
 const data=page([a,b]);assert.equal(data.reports.length,2);assert.equal(data.reports[0].posted,a.releasedAt);assert.equal(data.reports[0].text,a.report);assert.equal(data.ties[0].b,'b');assert.equal(data.talk.length,1);
 for(const patch of [{ends:now},{title:'New version'},{status:'cancelled'},{releasedAt:now-4*864e5}]){
  const x=page([a,{...b,...patch}]);assert.equal(x.ties.length,0);assert.equal(x.brief,null);assert.equal(x.talk.length,0);
 }
 assert.equal(eligible({...a,releasedAt:now-432e5},now),false);
 assert.equal(eligible({...a,url:'https://test.org/2011/02/old'},now),false);
 assert.equal(safeURL('javascript:alert(1)'),'');assert.equal(safeURL('https://'),'');
});
test('cloud follow-ups are answered by the requested role with guarded text',async()=>{
 const q={id:'x',track:'airspace',role:'FAA routing',title:'Miami arrivals',priority:3,releasedAt:now};
 const calls=[];const ai={id:'test',ask:async(s,i,schema,tier)=>{calls.push(tier);return schema.properties.answer?{answer:'Miami arrivals.'}:schema.properties.report?{report:'Miami arrivals.',question:'Miami arrivals?'}:{brief:'Miami arrivals.',related:[],question:'Check Miami?'}}};
 const r=await reviewRelease(q,[],ai,()=>{});assert.equal(r.talk.length,2);assert.deepEqual(calls,['manager','lead','lead','manager']);
});
test('only queued releases show as waiting, never the unreviewed baseline',()=>{
 const items=['base','pending'].map(id=>({id,releasedAt:now,title:id}));
 assert.deepEqual(snapshot({at:now,items,waiting:['pending']},[],now).releases.map(x=>x.id),['pending']);
});

import {freeReview} from './free.mjs';
test('free reviewer restricts selection to evidence and skips models on routine items',async()=>{
 const q={id:'q',track:'airspace',title:'Route change',remarks:'SEE DYNAMIC LIST FOR UPDATES. MIAMI ARRIVALS. IMPLEMENTED DUE TO SPECIAL OPERATIONS.',releasedAt:now,priority:3};
 const roles=[],cpu={async select(role){roles.push(role);return 0}};
 const r=await freeReview(q,[],cpu);
 assert.deepEqual(roles,['manager','lead']);assert.equal(r.by,'qwen');assert.equal(r.report,'MIAMI ARRIVALS. IMPLEMENTED DUE TO SPECIAL OPERATIONS.');
 assert.ok(!r.brief.includes('Cuba'));
 const routine=await freeReview({...q,priority:0},[],cpu);assert.equal(roles.length,2);assert.equal(routine.by,'rules');
 const broken=await freeReview(q,[],{select:async()=>99});assert.equal(broken.by,'rules');assert.equal(broken.report,r.report);
 const capped=await freeReview(q,[],cpu,()=>{throw Error('cap')});assert.equal(capped.by,'rules');assert.equal(roles.length,2);
});

import {plain,present,route} from './plain.mjs';
import {lead} from '../hosted/data.mjs';
import {details} from '../meridian/feeds.mjs';
test('FAA messages and program periods are read, not just remarks',()=>{
 const d=details('<pre>MESSAGE: SEVERAL OCEANIC ROUTES ARE CLOSED DUE TO VOLUME.\nUSERS SHOULD FILE ALTERNATE ROUTING.\n\nEVENT TIME: 26/1430 - 27/0000\nCONSTRAINED FACILITIES: ZNY\nEFFECTIVE TIME: 261100-270000\n</pre>','2026-12-26');
 assert.equal(d.remarks,'SEVERAL OCEANIC ROUTES ARE CLOSED DUE TO VOLUME. USERS SHOULD FILE ALTERNATE ROUTING.');assert.equal(d.from,Date.parse('2026-12-26T14:30Z'));assert.equal(d.until,Date.parse('2026-12-27T00:00Z'));
});
test('FAA message text is found after the labels too',()=>{
 const d=details('<PRE>ATCSCC ADVZY 061 DCC 12/26/2026 ARRIVAL DELAYS\nEVENT TIME: 26/1200 - 27/0200\nCONSTRAINED FACILITIES: ZJX ZMA\n\nMESSAGE:\nUSERS CAN EXPECT ARRIVAL DELAYS OF UP TO 30 MINUTES.\n\n</PRE><P>EFFECTIVE TIME:&nbsp;</P></TD><TD>261153-270230</TD>','2026-12-26');
 assert.equal(d.remarks,'USERS CAN EXPECT ARRIVAL DELAYS OF UP TO 30 MINUTES.');
});
test('plain wording keeps source facts, status and quotes without guessing',()=>{
 const faa={role:'FAA routing',track:'airspace',at:now,releasedAt:now,url:'https://x.gov/1'},gdp={...faa,id:'g',title:'SFO · CDM GROUND DELAY PROGRAM',remarks:'Reason: STAFFING / STAFFING. Average delay: 107. Maximum delay: 346.'};
 const p=plain(gdp);assert.match(p.text,/San Francisco.*short staffing.*1 hour 47 minutes, longest 5 hours 46 minutes.*No end time/);
 assert.match(plain({...gdp,title:'SFO · CDM PROPOSED GROUND DELAY PROGRAM'}).text,/not in force/);
 const mia=plain({...faa,title:'FCA RQD / NAME: FCA022:MIA_AND_SATS_VIA_DEEP_WATER / CONSTRAINED AREA: ZJX/ZMA / VALID: X',remarks:'SEE DYNAMIC LIST FOR UPDATES. THIS ROUTE IS FOR INTERNATIONAL ARRIVALS TO MIA AREA. IMPLEMENTED DUE TO SPECIAL OPERATIONS.'});
 assert.equal(mia.headline,'Required route: Miami and nearby airports via deep water');assert.ok(mia.text.includes('“THIS ROUTE IS FOR INTERNATIONAL ARRIVALS TO MIA AREA. IMPLEMENTED DUE TO SPECIAL OPERATIONS.”'));assert.ok(!/Cuba|militar/i.test(mia.text));
 assert.equal(route('FCA020:MIA_VIA_MOGAE'),'Miami via MOGAE');assert.ok(route('GA_TO_SUA').endsWith('SUA'));
 assert.match(plain({...faa,title:'FCA RQD / NAME: X / CONSTRAINED AREA: CZY / VALID: Y'}).text,/Toronto/);
 const late=present([{...faa,id:'d',title:'MCO AND SOUTH FLORIDA AIRPORTS DEPARTURE DELAYS',remarks:'USERS CAN EXPECT DEPARTURE DELAYS OF 60 TO 120 MINUTES DUE TO VOLUME.'}],[])[0];assert.match(late.headline,/up to 2 hours/);assert.equal(late.level,'important');assert.match(plain({...faa,title:'LA BASIN AIRPORTS DEPARTURE DELAYS',remarks:'EXPECT DELAYS IN EXCESS OF 30 MINUTES.'}).headline,/: over 30 minutes$/);assert.equal(present([{...faa,id:'f',title:'FCAPV3 · CDM AIRSPACE FLOW PROGRAM',remarks:'Reason: VOLUME / VOLUME. Average delay: 264.'}],[])[0].level,'important');
 const nas={id:'n',role:'Airport disruptions',track:'airports',title:'SFO · other · 1 hour and 47 minutes average',at:now,releasedAt:now,url:'https://x.gov/2'};
 assert.match(plain({...nas,title:'HNL · !HNL 11/428 HNL AD AP CLSD TO F-35 VTOL 2611261248-2712291800'}).text,/does not close.*Dec 29, 2027/);
 const rows=present([{...gdp,was:{num:'081',ends:now,basis:'same name'},ends:now+36e5},nas],[nas]);
 assert.equal(rows[0].level,'important');assert.equal(rows[0].links[0].id,'n');assert.match(rows[0].talk[0].a,/appears to replace.*moved from/);assert.match(rows[0].talk[1].a,/one source/);
 assert.match(present([gdp],[])[0].talk[0].a,/No matching entry/);assert.match(lead(rows).text,/San Francisco \(107 minutes\)/);
});
