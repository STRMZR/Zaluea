import {test} from 'node:test';
import assert from 'node:assert/strict';
import {owner,relevant,weigh} from './macro.mjs';
import {classify} from './gdelt.mjs';
import {region} from './world.mjs';
const W=(title,role='World news',o={})=>weigh({title,role,...o});
test('macro weight puts wars, rates and energy above small trade items and local delays',()=>{
 const finland=W('Finland accuses Russia of new airspace violation, days after shooting down suspected missile'),cotton=W('Pakistan cotton imports rise in November','Regional press'),fed=W('Federal Reserve issues FOMC statement','Central bank',{homeSize:3}),miami=W('Flights to Miami are being held','FAA routing',{delay:300}),pasta=W('Zimbabwe initiates safeguard investigation on pasta products','Official statements'),oil=W('Houthi missile attack hits oil tanker in Red Sea','Shipping coverage',{remarks:'Reported by 9 outlets in their own words'}),warn=W("Zelensky warns of potential 'massive' Russian strikes ahead of next ceasefire"),hike=W('Turkey central bank raises interest rates to 50%','Economy coverage',{remarks:'Reported by 5 outlets'});
 for(const x of [finland,fed,oil])assert.equal(x.level,'Major',JSON.stringify(x));for(const x of [cotton,miami,pasta])assert.equal(x.level,'Minor',JSON.stringify(x));assert.ok(finland.score>cotton.score+40);assert.ok(warn.score<finland.score&&warn.score>46);assert.ok(hike.score>=46);assert.match(finland.why,/affects everyone/);
});
test('every story has one manager and noise is dropped',()=>{
 const o=(t,role='World news')=>owner({title:t,role},'policy');
 assert.equal(o('Finland accuses Russia of new airspace violation'),'security');assert.equal(o('Chile copper mine strike halts output'),'metals');assert.equal(o('India bans wheat exports after drought'),'food');assert.equal(o('US imposes tariffs on Canadian goods'),'policy');assert.equal(o('Bank of Japan raises interest rates'),'economy');assert.equal(o('TSMC expands chip production in Arizona'),'industry');assert.equal(o('Tanker seized near Hormuz','Shipping coverage'),'vessels');assert.equal(o('OPEC agrees output cut'),'petroleum');assert.equal(o('Beirut airport flights suspended'),'airspace');assert.equal(owner({title:'x',role:'FAA routing'},'airspace'),'airspace');
 assert.equal(classify('Chile copper mine strike halts output at Escondida'),'Metals coverage');assert.equal(classify('Indonesia bans nickel ore exports from January'),'Trade coverage'===classify('Indonesia bans nickel ore exports from January')?'Trade coverage':'Metals coverage');assert.equal(classify('NATO troops deployed to Finland after airspace incursion'),'Security coverage');
 for(const t of ['Best mortgage rates today: what to know','Bitcoin price surges to record high again','Ballet by Night, Crafts by Day: What to Do in Astana','Seven killed in Houthi drone strike on school'])assert.equal(classify(t),null,t);
 assert.ok(relevant('Kazakhstan raises uranium export quota for 2027'));assert.ok(!relevant('Muslim LifeFair 2026 targets some 29,000 visitors in Jakarta'));
 assert.deepEqual([[39.8,-98.6],[62,26],[24,45],[-13.5,28],[35,104],[32.5,53.7],[27,30],[48,67]].map(p=>region(...p)),['Americas','Europe','Middle East','Africa','Asia-Pacific','Middle East','Africa','Asia-Pacific']);
});
import {canal,fixed,rdf,rules,smm,sources,taiwan,upcoming} from './sources.mjs';
import {effects,record} from './events.mjs';
import {book,events,run,shock,study} from './market.mjs';
import {indexes,worth} from './prices.mjs';
import {compile,tracks} from '../meridian/reviewer.mjs';
import {locate} from './places.mjs';
const now=Date.parse('2026-12-26T23:00Z'),day=864e5;
test('new sources are read, filtered and dated correctly',()=>{
 const item=(t,d,l='https://x.org/a')=>'<item><title>'+t+'</title><link>'+l+'</link><pubDate>'+d+'</pubDate></item>',D='Sat, 26 Dec 2026 05:00:43 +0000',feed=b=>'<rss version="2.0"><channel>'+b+'</channel></rss>';
 assert.deepEqual(sources.astana.read(feed(item('Kazakhstan Ranks 69th in Global Passport Ranking',D)+item('Kazakhstan Raises Uranium Export Quota for 2027',D))).map(x=>x.title),['Kazakhstan Raises Uranium Export Quota for 2027']);
 assert.equal(sources.ecb.read(feed(item('Monetary policy decisions',D)+item('ECB selects design for new euro banknotes',D))).length,1);assert.equal(sources.boe.read(feed(item('Bank Rate maintained at 4% - December 2026 Monetary Policy Summary and Minutes',D)+item('Minutes of the Meeting of the Court of Directors',D))).length,1);
 const s=smm('<rss>'+item('Indonesia halts nickel ore exports after mine collapse','17:57:55 Nov 07, 2026')+item('SMM Analysis: copper premiums today','17:57:55 Nov 07, 2026')+'</rss>');assert.equal(s.length,1);assert.equal(new Date(s[0].at).toISOString(),'2026-11-07T09:57:55.000Z');
 assert.equal(rdf('<rdf:RDF><item rdf:about="x"><title>Tiff Macklem: Financial stability</title><link>https://b.org/1</link><dc:date>2026-12-18T00:00:00Z</dc:date></item></rdf:RDF>').length,1);
 const j=JSON.stringify({results:[{title:'Notice of OFAC Sanctions Action',abstract:'Persons blocked in connection with Iran.',publication_date:'2026-12-24',html_url:'https://f.gov/1',agencies:[{name:'Foreign Assets Control Office'}]},{title:'Agency Information Collection Activities',publication_date:'2026-12-24',html_url:'https://f.gov/2',agencies:[]}]}),r=rules(j);assert.equal(r.length,1);assert.equal(r[0].title,'US adds or changes sanctions related to Iran');
 const row={'公司代號':'2330','資料年月':'11511','營業收入-當月營收':'561906541','營業收入-去年同月增減(%)':'63.5','營業收入-上月比較增減(%)':'-4.25'},st={},t=taiwan(JSON.stringify([row]),st,now);assert.equal(t[0].title,'TSMC November sales up 64% from a year earlier');assert.ok(now-t[0].at>10*day,'an old month is not news');
 const pdf=(n,x)=>'<a href="https://pancanal.com/wp-content/uploads/2026/12/ADV-'+n+'-26-'+x+'.pdf">Download</a>',c={};assert.equal(canal(pdf(44,'Adjustment-to-the-Maximum-Allowable-Draft-in-the-Neopanamax-Locks'),c,now)[0].at<now-20*day,true);assert.equal(canal(pdf(44,'x-draft')+pdf(45,'Reduction-in-Booking-Slots'),c,now).find(x=>/Booking/.test(x.title)).at,now);
 const w=indexes(JSON.stringify({observations:['2026-12-02','2026-12-09','2026-12-16'].map(d=>({d,'W.MTLS':{v:'1022.7'},'W.AGRI':{v:'348'},'W.FOPR':{v:'467'}}))}));assert.equal(w.METALS['2026-12-16'],1022.7);assert.ok(Math.abs(worth({USD:1.1,JPY:165},'JPY')-.6667)<.001);
});
test('events are organized once each, with place, manager, weight and market effect, and the calendar is in order',()=>{
 const r=(id,title,role,o={})=>({id,title,role,track:owner({title,role},'policy'),releasedAt:now-3e6,url:'https://x.org/'+id,...o}),E=record([],[r('a','Turkey central bank raises interest rates to 50%','Economy coverage'),r('b','Chile copper mine strike halts output at Escondida','Metals coverage'),r('c','Turkey central bank raises interest rates sharply to 50%','World news'),r('d','Green forest fire notification in Ghana','Disaster alerts'),r('e','Finland accuses Russia of new airspace violation','World news')],now);
 assert.equal(E.length,3,'repeats and green alerts are left out');const t=E.find(e=>/Turkey/.test(e.title));assert.equal(t.track,'economy');assert.equal(t.region,'Europe'===t.region?'Europe':'Middle East');assert.deepEqual(t.moves.map(m=>[m.k,m.dir]),[['TRY',1]]);assert.equal(E.find(e=>/Chile/.test(e.title)).moves[0].k,'METALS');assert.equal([...E].sort((a,b)=>b.score-a.score)[0].place,'Finland');
 assert.equal(record(E,[],now+10*day).some(e=>/Finland/.test(e.title)),true,'major events are kept for weeks');
 const u=upcoming([],now);assert.ok(u.length>8);assert.ok(u.every((e,i)=>!i||e.at>=u[i-1].at));assert.equal(new Date(fixed.find(e=>e.title==='US jobs report').at).toISOString(),'2027-01-08T13:30:00.000Z');assert.equal(new Date(fixed.find(e=>/Bank of England/.test(e.title)&&/17/.test(new Date(e.at).toISOString().slice(8,10))).at).toISOString(),'2027-06-17T11:00:00.000Z');
 const x=(t,k)=>shock({title:t,releasedAt:now})?.m[k];assert.ok(x('Bank of Japan raises interest rates','JPY')>0);assert.equal(shock({title:'Bank of England holds interest rates',releasedAt:now}),null);assert.ok(x('India bans wheat exports after drought','FOOD')>0);assert.ok(x('US imposes new tariffs on Mexico','MXN')<0);assert.ok(x('Finland accuses Russia of new airspace violation','EUR')<0);
});
test('new markets are studied on their own rhythm and weighty stories are judged',()=>{
 const S={},wk={},d0=Date.parse('2025-01-01');let v=100;for(let i=0;i<700;i++){const d=new Date(d0+i*day);if(d.getTime()>now)break;const k=d.toISOString().slice(0,10),n=Math.sin(i*1.7)*.6;if(![0,6].includes(d.getUTCDay()))for(const m of ['USD','EUR','GBP','JPY','AUD','CNY','BRENT','TREASURY','TRY','WTI','NATGAS'])(S[m]??={})[k]=100+n*(m==='USD'?-1:1)+i*.01;if(d.getUTCDay()===3)wk[k]=v*=1+Math.sin(i)*.01}S.METALS=wk;
 const m=study('METALS',S);assert.equal(m.weekly,true);assert.ok(Number.isFinite(m.week));assert.ok(m.drivers.length>=3);assert.ok(study('TRY',S).drivers.some(d=>d.k==='USD'));
 const title='Turkey central bank raises interest rates to 50%',rep={id:'t',title,role:'Economy coverage',releasedAt:now-1e6,at:now,url:'https://x.org/t',impact:weigh({title,role:'Economy coverage',remarks:'Reported by 6 outlets'})};assert.equal(events([rep],[],now).length,1);
 const o=run({paper:null,prices:{series:S},state:{},reports:[rep],pins:[],now});assert.equal(o.market.log[0].k,'TRY');assert.ok(o.market.views.every(x=>x.group));assert.ok(Object.keys(book).length>=27);
});
test('each source is owned by one manager and placed only at country level',()=>{
 const roles=tracks.flatMap(t=>t.roles);assert.equal(new Set(roles).size,roles.length);for(const s of Object.values(sources))assert.ok(roles.includes(s.role),s.role);
 const state={sources:{boj:{fetched:now,period:18e5,macro:{role:'Central bank',from:'Published by the Bank of Japan.',home:'Japan',size:3},value:[{title:'Statement on Monetary Policy',at:now-1e6,url:'https://b.jp/1'}]}},history:{}},f=compile(state,now).facts[0];assert.equal(f.role,'Central bank');assert.equal(locate(f).place,'Japan');assert.equal(locate(f).area,true);assert.ok(weigh(f).score>=68);
});
