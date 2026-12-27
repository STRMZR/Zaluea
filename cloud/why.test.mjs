import {test} from 'node:test';
import assert from 'node:assert/strict';
import {chance,clue,holiday,investigate,rarity,remember,weather} from './why.mjs';
import {fade,judge,reversals,rules,run,simulate} from './market.mjs';
const now=Date.parse('2026-12-26T23:30Z'),hr=36e5,row=(id,title,remarks='',o={})=>({id,track:'airspace',role:'FAA routing',title,remarks,status:'active',releasedAt:now-hr,ends:now+4*hr,priority:1,url:'https://www.fly.faa.gov/'+id,...o}),gdp=(c,why,avg)=>row('G'+c,c+' · CDM GROUND DELAY PROGRAM','Reason: '+why+' / '+why+'. Average delay: '+avg+'. Maximum delay: 300.');
const florida=[gdp('APF','VOLUME',185),gdp('SUA','VOLUME',145),gdp('MIA','VOLUME',60),gdp('SFO','STAFFING',89)];
test('delays in one region are found, tested against chance and explained with evidence both ways',()=>{
 const w=investigate({items:florida,now}),p=w.open[0];assert.equal(w.open.length,1);assert.match(p.title,/Three Florida airports/);assert.equal(p.members.length,3);assert.equal(p.best,'Holiday travel peak');assert.equal(p.label,'Likely');assert.match(p.verdict,/no source says it outright/);
 assert.ok(p.chance.p>0&&p.chance.p<.2);assert.match(p.chance.text,/picked at random/);assert.equal(p.lasting,.4);assert.ok(p.talk.length>=3);assert.match(p.causes.find(c=>c.name==='Short staffing').against[0].t,/San Francisco/);
 assert.equal(investigate({items:[gdp('APF','VOLUME',185),gdp('SFO','VOLUME',89),gdp('DEN','WIND',60)],now}).open.length,0,'scattered delays are not a pattern');
});
test('weather stated by the FAA and measured beats the holiday guess, clear skies count against weather',()=>{
 const wx=Object.fromEntries(['APF','SUA','MIA'].map(c=>[c,weather('METAR K'+c+' 262153Z 18024G38KT 1 1/2SM +TSRA BKN008 25/24 A2980 RMK AO2')]));assert.deepEqual(wx.APF.bad.length,3);assert.equal(wx.APF.vis,1.5);
 const p=investigate({items:florida.map(r=>({...r,remarks:r.remarks.replace(/VOLUME/g,'THUNDERSTORMS')})),wx,now}).open[0];assert.equal(p.best,'Weather at the airports');assert.equal(p.label,'Stated');assert.match(p.verdict,/^The source gives/);
 const fine=weather('KAPF 262153Z 05008KT 10SM FEW030 26/18 A3009');assert.deepEqual(fine.bad,[]);const q=investigate({items:florida,wx:{APF:fine,SUA:fine,MIA:fine},now}).open[0].causes.find(c=>/Weather/.test(c.name));assert.equal(q.label,'Unlikely');assert.match(q.against[0].t,/all three/);assert.equal(weather('garbage'),null);
});
test('a cause must come before its effect, and findings are followed until they end',()=>{
 const day=i=>new Date(Date.parse('2024-12-20T00:00Z')+i*864e5).toISOString().slice(0,10),series={BRENT:Object.fromEntries(Array.from({length:700},(_,i)=>[day(i),80+Math.sin(i/9)]))},view=(k,week)=>({k,week,month:0,price:90,unit:'$/barrel',date:'2026-12-22'}),market={views:[view('BRENT',12),view('WTI',11),view('GASOLINE',8),view('DIESEL',8),view('USD',.1)]},story=(id,at)=>({id,role:'Maritime press',title:'Houthi missile strikes oil tanker in Red Sea',releasedAt:at,url:'https://x.org/'+id});
 const late=investigate({items:[story('l',now-hr)],market,series,now}).open[0],mid=x=>x.causes.find(c=>/Middle East/.test(c.name));assert.equal(late.id,'prices:oil');assert.equal(mid(late).for.length,0,'news after the move is not a cause');
 const heard=remember([story('e',Date.parse('2026-12-20T12:00Z'))],[],now);assert.equal(mid(investigate({items:[],market,series,old:{open:[],heard},now}).open[0]).for.length,1);
 const a=investigate({items:florida,now}),b=investigate({items:florida,old:a,now:now+6e5});assert.equal(b.open[0].since,now);assert.equal(b.open[0].history.length,1);assert.deepEqual(b.open[0].talk,a.open[0].talk);const c=investigate({items:[],old:b,now:now+3*hr});assert.equal(c.open.length,0);assert.equal(c.past[0].held,true);
 assert.ok(clue(a,{title:'Airlines warn of busiest holiday travel day on record'}));assert.ok(!clue(a,{title:'Museum opens new wing'}));
});
test('helpers: chance, holidays and rarity',()=>{assert.equal(chance(5,3),chance(5,3));assert.ok(chance(5,4)<chance(5,2));assert.match(holiday(now),/Christmas/);assert.match(holiday(Date.parse('2026-11-25T20:00Z')),/Thanksgiving/);assert.equal(holiday(Date.parse('2026-10-14T20:00Z')),'');assert.equal(rarity({'2026-01-01':1},5),null)});
test('news that is priced in switches to mean reversion with its own exits',()=>{
 const days=[],S={};let t=Date.parse('2025-01-02T00:00Z'),i=0,x=80;while(days.length<300){if(![0,6].includes(new Date(t).getUTCDay()))days.push(new Date(t).toISOString().slice(0,10));t+=864e5}
 for(const d of days){i++;const c=i%20;x*=c===10||c===11||c===12?1.03:c>12&&c<19?.9853:1+(i%2?.002:-.002);S[d]=x}
 const r=reversals(S);assert.ok(r.n>=8&&r.hit>=.5&&r.avg>0,'a market that snaps back is measured as one');
 const v={related:.4,trend:.3,supply:null,z3:2.6,gap:4,sigma:.015},j=judge('BRENT',.8,v);assert.equal(j.priced,true);assert.equal(judge('BRENT',.2,v).priced,false,'weak news is not priced-in news');
 const f=fade(j,v,S);assert.equal(f.dir,-1);assert.equal(f.no,'');assert.equal(f.style,'fade');assert.match(fade(j,v,S,{seen:false}).no,/before this news/);assert.match(fade(j,v,S,{lasting:'low us stocks'}).no,/lasting cause/);
 const up=Object.fromEntries(days.map((d,n)=>[d,80*1.0015**n*1.05**Math.floor(n/15)*(n%2?1.002:1)]));assert.ok(fade(j,v,up).risk<rules.fadeRisk,'half size when the record disagrees');
 const P={BRENT:{'2026-12-28':100,'2026-12-29':100,'2026-12-30':98,'2026-12-31':96.5}},o={id:'a',at:Date.parse('2026-12-28T18:00Z'),k:'BRENT',dir:-1,size:1000,stop:.06,target:.03,hold:7,style:'fade'};assert.equal(simulate([o],P,o.at).closed[0].why,'Came back as expected');
});

import {reply,handoff,find} from '../hosted/chat.mjs';
import {snapshot} from '../hosted/data.mjs';
import {digest} from './digest.mjs';
test('the lead answers from its own findings, follows the thread and admits gaps',()=>{
 const items=[...florida,{id:'k',track:'vessels',role:'Maritime press',title:'Tankers collide off South Korea',remarks:'',releasedAt:now-hr,url:'https://x.org/k'}],reports=items.map(r=>({...r,at:now,report:r.title,text:r.title+' text',headline:r.title,level:'routine'})),why=investigate({items,now}),current={at:now,items},s=snapshot(current,reports,now,[],why),ctx={...s,at:now,market:null,health:null};
 assert.equal(s.why.open.length,1);assert.ok(s.ties.length>=2);assert.ok(s.reports.find(r=>r.id==='GAPF').cause);assert.ok(s.talk.some(m=>/holiday/i.test(m.q)));
 const a=reply('Why are the Florida airports delayed?',ctx);assert.equal(a.topic,'airports:Florida');assert.match(a.say[0],/holiday travel peak/);
 const then=q=>reply(q,ctx,{topic:a.topic}).say.join(' ');assert.match(then('is that a coincidence?'),/picked at random/);assert.match(then('how sure are you?'),/my own conclusion/);assert.match(then('what else could it be?'),/Short staffing/);assert.match(then('I think it is the weather'),/unlikely|Weather/i);assert.match(then('maybe it is the military?'),/special operations|routes/);assert.match(then('when will it end?'),/FAA expects/);
 assert.match(reply('what happened in South Korea?',ctx).say[0],/Tankers collide/);assert.equal(reply('best pizza in Rome',ctx).sure,false);assert.match(reply('should I buy oil?',ctx).say[0],/can't tell you/);assert.match(reply('what matters right now?',ctx).say.join(' '),/Smaller.*Florida/);
 const h=handoff([{me:'Why?'},{say:['Because.']}],'And now?');assert.match(h,/lead\.md/);assert.match(h,/Me: Why\?\nLead: Because\./);assert.ok(h.length<6000);
 const md=digest({current,reports,pins:[],why,market:null,health:null,now});assert.match(md,/### Three Florida airports/);assert.match(md,/Causes considered/);assert.ok(!/undefined|NaN/.test(md));
 assert.deepEqual(snapshot(current,reports,now,[],{at:now,open:[{id:'x',title:5}]}).why.open,[]);
});

import {details} from '../meridian/feeds.mjs';
import {crossing,ends,routes} from './paths.mjs';
test('flight lines use only the places a notice names, and find what lies across them',()=>{
 const pre=b=>'<pre>'+b+'\n</pre>',day='2026-12-26';
 const route=details(pre('NAME: FCA024:FLL_OPF_VIA_PLUMP\nCONSTRAINED AREA: ZJX/ZMA\nINCLUDE TRAFFIC: CZY/KBOS/KDTW/KFN\nT/KJFK/ZTL DEPARTURES TO KFLL/KO\nPF\nFACILITIES INCLUDED: ZBW/ZDC\nFLIGHT STATUS: ALL_FLIGHTS\nREMARKS: X'),day);assert.deepEqual(route.flow,{from:['CZY','KBOS','KDTW','KFNT','KJFK','ZTL'],to:['KFLL','KOPF']});
 const held=details(pre('CTL ELEMENT: SFO\nELEMENT TYPE: APT\nFLT INCL: ALL CONTIGUOUS US DEP\nDEP SCOPE: (MANUAL) ZLA ZAU ZTL\n ZNY\nMAXIMUM DELAY: 416\nAVERAGE DELAY: 89'),day);assert.deepEqual(held.flow,{from:['ZLA','ZAU','ZTL','ZNY'],to:['KSFO']});
 assert.equal(details(pre('CTL ELEMENT: FCAJY3\nDEP SCOPE: ZLA ZAU\nX: 1'),day).flow,undefined,'an area with no named destination gets no line');assert.equal(details(pre('INCLUDE TRAFFIC: KBOS DEPARTURES TO KMIA AND KJFK DEPARTURES TO KTPA\nVALID: X'),day).flow,undefined,'an unclear list is left out');
 const item={...gdp('MIA','VOLUME',60),flow:{from:['KBOS','KJFK','ZBW'],to:['KMIA','KOPF']}},staff=row('S','FCA RQD / NAME: FCA046:MIDWEST_TO_ATL','DUE TO ZDC AREA 1 STAFFING CONSTRAINT.'),e=ends(item);assert.equal(e.to.length,1,'neighbouring airports share a line');
 const news={id:'n',role:'World news',title:'Storm shuts roads across North Carolina',releasedAt:now-hr,url:'https://x.org/n'},far={...news,id:'f',title:'Storm shuts roads across Oregon'},L=routes([item,staff,news,far],[],now);assert.deepEqual(L.GMIA.cross.map(x=>x.kind).sort(),['control','news']);assert.match(L.GMIA.cross.find(x=>x.kind==='control').title,/Washington control center is short of staff/);
 assert.equal(crossing(e,[{title:'x',lat:25.8,lon:-80.3,reach:300}]).length,0,'trouble at the destination is not on the way');
 const w=investigate({items:[...florida.filter(r=>r.id!=='GMIA'),item,staff,news],now}),c=w.open[0].causes.find(c=>/paths/.test(c.name));assert.match(c.label,/Likely|Possible/);assert.match(c.for[0].t,/Washington control center/);
});
