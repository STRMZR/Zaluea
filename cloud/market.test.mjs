import {test} from 'node:test';
import assert from 'node:assert/strict';
import {deflateRawSync} from 'node:zlib';
import {changed,classify,firstReport,ownTime,gdelt,gdeltDue,readFile,stories,tidy} from './gdelt.mjs';
import {present} from './plain.mjs';
import {age,priorities,weight} from '../hosted/data.mjs';
import {bondIndex,daily,dollar,due,expected,history,rates,refresh,yields} from './prices.mjs';
import {companies,context,fit,judge,newsCheck,openHours,run,rules,shock,simulate,size,study} from './market.mjs';
import {drawdown,luck,score} from './metrics.mjs';
import {updatePins} from './pins.mjs';
import {fed} from '../meridian/feeds.mjs';
// Worked out separately with NumPy.
const EXPECT={"sharpe": 4.31, "sortino": 7.24, "vol": 9.83, "mdd": -1.2, "skew": -0.4, "kurt": -0.83, "beta": 2.0, "psr": 88};
const now=Date.parse('2026-12-28T18:00Z'),day=864e5;
const bd=(from,n)=>{const o=[];for(let t=Date.parse(from);o.length<n;t+=day)if(![0,6].includes(new Date(t).getUTCDay()))o.push(new Date(t).toISOString().slice(0,10));return o};
const row=(d,site,url,title,src='1')=>{const c=Array(27).fill('');c[0]='x';c[1]=d;c[2]=src;c[3]=site;c[4]=url;c[26]='<PAGE_TITLE>'+title+'</PAGE_TITLE>';return c.join('\t')};
const zip=t=>{const n=Buffer.from('a.csv'),d=deflateRawSync(Buffer.from(t)),h=Buffer.alloc(30);h.writeUInt32LE(0x04034b50,0);h.writeUInt16LE(8,8);h.writeUInt16LE(n.length,26);return Buffer.concat([h,n,d])};
test('GDELT keeps transport and energy stories that two outlets wrote separately',async()=>{
 assert.equal(classify('Oil tanker struck by drone in Red Sea, crew safe'),'Shipping coverage');assert.equal(classify('Explosion shuts major oil refinery in Texas'),'Energy coverage');assert.equal(classify('Airspace closed after missile attack near capital'),'Aviation coverage');
 for(const t of ['Tanker truck fire closes highway near Springfield','Refinery stocks to watch as crude jumps after attack','Opinion: why the pipeline attack changes everything','Local football team wins after airport delay cancelled','Port St. Lucie man arrested after fire at home','Fury over airspace violation as WW3 fears soar','Seven killed in Houthi drone strike on school'])assert.equal(classify(t),null,t);
 assert.equal(tidy('Tanker hit in Red Sea &#x2019;again&#x2019; | Example News'),'Tanker hit in Red Sea ’again’');
 const f=readFile(zip([row('1','reuters.com','https://reuters.com/a','Oil tanker struck by drone in Red Sea, crew safe'),row('1','b.org','https://b.org/a','Football scores roundup for the weekend games'),row('1','c.org','ftp://c','x'),''].join('\n')),now);assert.equal(f.total,2);assert.equal(f.rows.length,1);
 const p=(t,d,a=now)=>({t,d,u:'https://'+d+'/1',at:a,role:classify(t)}),one='Oil tanker struck by drone in Red Sea, crew safe';
 assert.equal(stories([p(one,'a.com'),p(one,'b.com'),p(one,'c.com')],[],[],now).map(s=>[s.early,s.outlets]).join(),'true,1','one wire story copied three times is one unconfirmed source');
 assert.equal(stories([p('Seven killed after missile hits oil tanker in Red Sea','a.com'),p('Seven killed after missile hits oil tanker in Red Sea, officials say','b.com')],[],[],now)[0].early,true,'a trimmed copy is not a second report');
 const two=stories([p(one,'a.com'),p(one,'b.com'),p('Drone strikes oil tanker in Red Sea off Yemen','reuters.com')],[],[],now);assert.equal(two.length,1);assert.equal(two[0].outlets,2);assert.match(two[0].url,/reuters/);
 assert.equal(stories([p(one,'a.com'),p('Drone strikes oil tanker in Red Sea off Yemen','reuters.com')],[],['Red Sea: drone hits oil tanker'],now).length,0,'already covered by another feed');
 assert.equal(stories([p(one,'a.com'),p('Drone strikes oil tanker in Red Sea off Yemen','reuters.com')],two,[],now).length,1,'not listed twice');
 const got=[],s={todo:[]},file=zip(row('1','reuters.com','https://reuters.com/a',one)),dl=async u=>{got.push(u.match(/\d{14}/)[0]);if(u.includes('20261228174500')&&got.length<9)throw Error('HTTP 404');return file};
 await gdelt(s,dl,[],now);assert.deepEqual(got,['20261228170000','20261228171500','20261228173000','20261228174500']);
 assert.ok(!gdeltDue(s,now+2*60000),'nothing to ask for 2 minutes later');await gdelt(s,dl,[],now+12*60000);assert.deepEqual(got.slice(4),['20261228174500','20261228180000'],'only the late file and the next new one');
 got.push('x','x','x','x');await gdelt(s,dl,[],now+24*60000);assert.ok(s.done.includes('20261228174500'));assert.equal(new Set(s.done).size,s.done.length);
});
test('a stricter filter also clears old pins',()=>{
 const old=t=>({id:t,title:t,role:'Shipping coverage',track:'vessels',links:[],pinnedAt:now,freshAt:now,releasedAt:now,strength:4,source:{title:t}});
 assert.deepEqual(updatePins([old('Seven killed in Houthi drone strike on school'),old('Oil tanker struck by drone in Red Sea')],[],[],now).map(p=>p.id),['Oil tanker struck by drone in Red Sea']);
});
test('Federal Reserve feed keeps decisions and drops routine notices',()=>{
 const item=t=>'<item><title>'+t+'</title><link>https://www.federalreserve.gov/x.htm</link><pubDate>Wed, 09 Dec 2026 19:00:00 GMT</pubDate></item>';
 const r=fed('<rss>'+['Federal Reserve issues FOMC statement','Federal Reserve announces revised tentative schedule of Federal Open Market Committee meetings in 2027','Agencies announce dollar thresholds for exemption','Agencies issue final rules to modernize the capital framework','Agencies extend comment period on capital requirement proposal',"Minutes of the Board's discount rate meetings on October 19"].map(item).join('')+'</rss>').map(x=>x.title);
 assert.deepEqual(r,['Federal Reserve issues FOMC statement','Agencies issue final rules to modernize the capital framework']);
});
test('official price pages are read correctly and only when something new is due',async()=>{
 const weeks=Array.from({length:8},(_,i)=>new Date(Date.UTC(2026,10,2+7*i))),mon='Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split(' '),lab=t=>mon[t.getUTCMonth()]+'-'+String(t.getUTCDate()).padStart(2,' ');
 const h=history('<table>'+weeks.map((w,i)=>'<tr><td>&nbsp;&nbsp;'+w.getUTCFullYear()+' '+lab(w)+' to '+lab(new Date(+w+4*day))+'</td>'+[0,1,2,3,4].map(j=>'<td>'+(i===7&&j>1?'':(80+i+j/10).toFixed(2))+'</td>').join('')+'</tr>').join('')+'</table>');
 assert.equal(h['2026-11-02'],80);assert.equal(h['2026-12-22'],87.1);assert.equal(h['2026-12-23'],undefined);
 const p=daily('<p>Wholesale Spot Petroleum Prices from Refinitiv, Retail Petroleum Prices from AAA. Financial Indicators from others.</p><h2>Wholesale Spot Petroleum Prices, 12/24/26 Close</h2><table><tr><td>Product</td><td>Area</td><td>Price</td></tr><tr><td rowspan=2>Crude Oil ($/barrel)</td><td>WTI</td><td>86.64</td><td>+2.6</td></tr><tr><td>Brent</td><td>93.05</td><td>+1.1</td></tr><tr><td rowspan=2>Heating Oil</td><td>NY Harbor</td><td>3.33</td><td>+1</td></tr><tr><td>Gulf Coast</td><td>3.27</td><td>+1</td></tr></table><h2>Retail Petroleum Prices</h2><h2>Financial Indicators, 12/24/26 Close</h2><table><tr><td>S&amp;P 500 Index</td><td>7318.07</td></tr></table>');
 assert.deepEqual([p.WTI,p.BRENT.v,p.HEATING.v,p.SPX],[{d:'2026-12-24',v:86.64},93.05,3.33,{d:'2026-12-24',v:7318.07}]);
 const y=yields('Date,"2 Yr","10 Yr"\n12/24/2026,4.85,5.04\n12/23/2026,4.86,5.03');assert.equal(y.ten['2026-12-24'],5.04);
 const b=bondIndex({'2026-12-23':5,'2026-12-24':5,'2026-12-28':5.1});assert.ok(Math.abs(b['2026-12-24']-100.0137)<.001);assert.ok(b['2026-12-28']<99.4&&b['2026-12-28']>99.2,'a 0.1 point rise costs about 0.8%');
 assert.ok(Math.abs(dollar({USD:1,JPY:100,GBP:1,CAD:1,SEK:10,CHF:1})-50.14348112*100**.136*10**.042)<1e-6);
 assert.equal(Object.keys(rates('<Cube><Cube time="2026-12-24"><Cube currency="USD" rate="1.0695"/><Cube currency="JPY" rate="173.21"/><Cube currency="GBP" rate="0.837"/><Cube currency="CHF" rate="0.92"/><Cube currency="SEK" rate="11.2"/><Cube currency="CAD" rate="1.53"/></Cube></Cube>')).length,1);
 assert.equal(expected(Date.parse('2026-12-28T12:00Z'),13,1),'2026-12-24');assert.equal(expected(Date.parse('2026-12-29T14:00Z'),13,1),'2026-12-28');
 assert.ok(!due({tried:1},'2026-12-28','2026-12-28',now));assert.ok(!due({tried:now-20*60000},'2026-12-24','2026-12-28',now,30));assert.ok(due({tried:now-31*60000},'2026-12-24','2026-12-28',now,30));assert.ok(!due({tried:now-31*60000,empty:2},'2026-12-24','2026-12-28',now,30),'backs off when nothing is new');
 let calls=0;const st={};await refresh(st,async()=>{calls++;throw Error('down')},now,async()=>{});const first=calls;await refresh(st,async()=>{calls++;throw Error('down')},now+3*60000,async()=>{});assert.equal(calls,first,'a failing source is not hammered every 3 minutes');
});
const ds=bd('2026-01-01',256),walk=(seed,s,start,mix)=>{let x=seed,v=start;const o={},r={};ds.forEach(d=>{x=(x*1103515245+12345)%2147483648;const e=(x/2147483648-.5)*2*s,q=(mix?.[d]??0)+e;r[d]=q;v*=Math.exp(q);o[d]=v});return {o,r}};
const world=()=>{const w=walk(1,.02,80),half=m=>Object.fromEntries(Object.entries(w.r).map(([d,r])=>[d,m*r]));return {WTI:w.o,BRENT:walk(2,.004,85,half(.95)).o,GASOLINE:walk(3,.012,2.4,half(.7)).o,DIESEL:walk(4,.01,3.2,half(.8)).o,HEATING:walk(5,.01,3.3,half(.8)).o,JET:walk(6,.01,3,half(.8)).o,PROPANE:walk(7,.02,1,half(.3)).o,NATGAS:walk(8,.035,3).o,USD:walk(9,.004,104,half(-.1)).o,TREASURY:walk(10,.004,100).o,SPX:walk(11,.01,7000).o}};
test('related markets are measured from real moves, not assumed',()=>{
 const S=world(),y=Object.fromEntries(ds.map((d,i)=>[d,Math.sin(i)])),x=Object.fromEntries(ds.map((d,i)=>[d,Math.cos(i*1.7)])),z=Object.fromEntries(ds.map(d=>[d,2*y[d]-3*x[d]]));
 const f=fit(z,{y,x});assert.ok(Math.abs(f.by.y.beta-2)<.06&&Math.abs(f.by.x.beta+3)<.09);assert.ok(f.r2>.99);
 const v=study('BRENT',S,{stocks:{WCESTUS1:{name:'Commercial crude',delta:-6000,usual:-1000,surprise:-2}},passages:-.5,change:-20});assert.equal(v.drivers[0].k,'WTI');assert.ok(v.drivers[0].corr>.9);assert.ok(v.r2>.8);assert.ok(v.supply>0,'falling stocks and fewer tankers both support crude');
 const flip={...S,USD:Object.fromEntries(ds.map(d=>[d,S.BRENT[d]*1.2]))},u=study('BRENT',flip).drivers.find(d=>d.k==='USD');assert.equal(u.usual,-1);assert.equal(u.seen,1);assert.ok(u.weight<=.5,'a link that flipped is trusted less');
});
test('stories become market effects only when the link is clear',()=>{
 const s=(title,o={})=>shock({title,releasedAt:now,...o});
 assert.ok(s('Houthi missile attack hits oil tanker in Red Sea').m.BRENT>.6);assert.equal(s('Korea Coast Guard Responds After Tankers Collide').m.BRENT,.15);assert.equal(s('Film festival opens in Cannes'),null);
 assert.ok(s('Fire shuts oil refinery in Louisiana').m.GASOLINE>s('Fire shuts oil refinery in Louisiana').m.WTI);assert.ok(s('OPEC agrees to raise output again').m.BRENT<0);assert.ok(s('OPEC+ extends production cuts').m.BRENT>0);
 assert.equal(s('Houthi attack on tanker as Red Sea ports reopen').m.BRENT,0);assert.ok(s('Strait of Hormuz closure lifted for ships').m.BRENT<0);assert.ok(s('US storm continues to disrupt holiday travel').m.NATGAS>0);
});
test('mines, broken ceasefires, talk and reversals are read the right way round',()=>{
 const s=(title,role)=>shock({title,role,releasedAt:now});
 for(const h of ['Iran says four tankers caught fire after hitting mines','Naval mines close Strait of Hormuz to shipping'])assert.ok(s(h).m.BRENT>.6,h);assert.ok(s('Chile copper mines halted by strike').m.METALS>0);
 assert.ok(s('Houthi attack on tanker in Red Sea despite ceasefire').m.BRENT>.6);assert.ok(s('Russia strikes Ukraine as ceasefire ends').m.BRENT>0);
 assert.ok(s('Israel and Iran agree ceasefire').m.BRENT<-.4);assert.ok(s('Trump rules out immediate attack on Iran').m.BRENT<0);assert.ok(s('Supreme Court struck down new Trump tariffs on Canada').m.CAD>0);assert.equal(s('Analysts downgrade Toyota as Japan sales slow'),null);
 const say=s('Trump: “We may be putting new Tariffs on Canada very soon!”','Leader posts').m.CAD,act=s('Trump: “I am hereby imposing a 25% TARIFF on Canada, effective January 15.”','Leader posts').m.CAD;assert.ok(act<-.4&&say<0&&say>-.3);
});
test('currencies share one limit, one event is one trade, and newer opposite news closes a trade',()=>{
 const none={open:[],waiting:[],equity:10000};assert.ok(size(none,'EUR',.004).size===2500);assert.equal(size({...none,waiting:[{k:'JPY',size:2500},{k:'GBP',size:2500}]},'EUR',.004).size,0);assert.ok(size({...none,waiting:[{k:'JPY',size:2500},{k:'GBP',size:2500}]},'WTI',.02).size>0);
 const S=world(),end=ds.at(-1),t=Date.parse(end+'T20:00Z');for(const k of ['WTI','BRENT','DIESEL','JET','HEATING'])for(const [i,d] of ds.slice(-12).entries())S[k][d]*=1+.004*i;
 const pin=(id,title,at=t)=>({id,title,url:'https://x.org/'+id,pinnedAt:at,releasedAt:at,strength:5,links:[],source:{title}}),go=(paper,pins,at=t)=>run({paper,prices:{series:S},state:{sources:{}},reports:[],pins,now:at}),one=pin('p','Houthi missile attack hits oil tanker in Red Sea'),two=pin('q','Second oil tanker struck by Houthi missile near Red Sea');
 const a=go(null,[one,two]);assert.equal(a.paper.orders.length,1);assert.ok(a.paper.log.some(l=>/already a trade/.test(l.no)));
 const b=go(a.paper,[one,two,pin('c','Israel and Iran agree ceasefire',t+36e5)],t+72e5);assert.match(b.paper.orders[0].quit.why,/Newer news/);
 const d=go(null,[one]);assert.equal(d.market.waiting.length,1);const c=run({paper:d.paper,prices:{series:S},state:{sources:{}},reports:[],pins:[one],search:{done:{'ev:p':{denial:{title:'Navy denies any tanker was hit',domain:'x.org'}}}},now:t+6e4});assert.equal(c.market.waiting.length,0);assert.match(c.paper.orders[0].cancel.why,/disputed/);assert.match(c.paper.log.find(l=>l.id==='p').no,/Cancelled/);assert.equal(c.market.equity,10000);
 // The story has left the feed, yet it is still judged when the first prices that include it arrive.
 const S2=world(),big=pin('w','Houthi missile attack hits oil tanker in Red Sea'),w=run({paper:null,prices:{series:S2},state:{sources:{}},reports:[],pins:[big],now:t});assert.equal(w.paper.watch.length,1);
 const next=new Date(t+3*day).toISOString().slice(0,10);for(const k of Object.keys(S2)){const last=Object.keys(S2[k]).sort().at(-1);S2[k][next]=S2[k][last]*(['WTI','BRENT','DIESEL','JET','HEATING','GASOLINE'].includes(k)?1.2:1)}
 const later=run({paper:w.paper,prices:{series:S2},state:{sources:{}},reports:[],pins:[],now:t+4*day}),l=later.paper.log.find(l=>l.id==='w');assert.equal(l.style,'fade');assert.ok(!/ran before this news/.test(l.no));
});
import {bluesky,decided,quoteFrom,truths,voice} from './voices.mjs';
import {owner,weigh} from './macro.mjs';
test('leaders: posts are cut to one relevant quote, talk is never Major, and nobody is credited with words said to them',()=>{
 const item=(text,type='original',id=1)=>`<item><title><![CDATA[x]]></title><link>https://www.trumpstruth.org/statuses/${id}</link><description><![CDATA[<p>${text}</p>]]></description><pubDate>Wed, 23 Dec 2026 23:35:59 +0000</pubDate><archive:postType>${type}</archive:postType><archive:removed>false</archive:removed></item>`;
 const r=truths('<rss><channel>'+item('Good morning! The Biggest Problem we have isn&#039;t China, it&#039;s the Fed, and their High Rates. More soon.')+item('Thank you for buying Boeing!','original',2)+item('Iran must make a deal now.','repost',3)+item('Gulf oil exports hit pre-war levels <a href="https://x.com/a">https://x.com/a</a>','original',4)+'</channel></rss>');
 assert.equal(r.length,1);assert.match(r[0].title,/^Trump: “The Biggest Problem/);assert.ok(r[0].summary.length<300);assert.throws(()=>truths('<html>'),/changed format/);
 const v=bluesky('Vance')(JSON.stringify({feed:[{post:{uri:'at://x/app.bsky.feed.post/abc',author:{handle:'jd-vance-1.bsky.social'},record:{text:'The new trade deal with Japan will bring back factories.',createdAt:'2026-12-20T10:00:00Z'}}},{reason:{},post:{uri:'at://x/y/z',author:{handle:'a'},record:{text:'Oil tariffs on China are back.',createdAt:'2026-12-20T10:00:00Z'}}}]}));assert.equal(v.length,1);assert.equal(v[0].url,'https://bsky.app/profile/jd-vance-1.bsky.social/post/abc');
 const p=(title,role='Leader posts')=>weigh({title,role});assert.equal(p('Trump: “We may put new Tariffs on Canada very soon!”').level,'Significant');assert.equal(p('Trump: “I am hereby imposing a 25% TARIFF on Canada, effective January 15.”').level,'Major');assert.ok(!decided('Trump to sign chip export controls into law soon'));
 assert.equal(voice("Trump warned Cuba action 'illegal' as FAA reroutes flights"),null);assert.equal(voice('Elon Musk\'s wedding tariffs film'),null);assert.equal(voice('Musk says new tariffs will hurt battery plants').name,'Musk');assert.equal(classify('Trump says no immediate plan to strike Iran, and oil drops'),'Leader statements');assert.equal(owner({title:'Trump says no plan to strike Iran',role:'Leader statements'},'leaders'),'leaders');
});
test('early reports show at once, confirm later, move on with the news and carry their true age',()=>{
 const H=36e5,t=now,p=(title,d,h)=>({t:title,d,u:'https://'+d+'/1',at:t-h*H,role:classify(title)}),one=p('Tanker catches fire after projectile strike off Saudi Arabia: UK maritime agency','aa.com.tr',.5);
 const e=stories([one],[],[],t);assert.equal(e[0].early,true);assert.equal(stories([one],e,[],t+7*H).length,0,'dropped when nobody confirms it');
 const ok=stories([one,p('Oil tanker struck by projectile near Saudi Arabia, crew safe','reuters.com',.2)],e,[],t);assert.equal(ok.length,1);assert.equal(ok[0].early,undefined);assert.equal(ok[0].outlets,2);
 const role=classify('Iran says two oil tankers catch fire after hitting sea mines near Hormuz'),old=[{title:'Iran says two oil tankers catch fire after hitting sea mines near Hormuz',url:'https://a.com/1',at:t-9*H,role,outlets:2,sites:['a.com'],count:2}],rows=[p(old[0].title,'a.com',9),p('Two more oil tankers catch fire after hitting sea mines east of Hormuz: Iran Navy','b.com',.5)];
 const up=stories(rows,old,[],t);assert.equal(up.length,1);assert.match(up[0].title,/^Two more/);assert.equal(up[0].since,t-9*H);assert.equal(up[0].at,t-.5*H);
 assert.ok(!changed('Russia strikes Ukraine as Christmas ceasefire ends','Russian forces bombard Kyiv in mutual attacks'));assert.ok(changed('Beirut airport resumes flights after protest','Protesters block Beirut airport'));
 const x={title:'Russia strikes Ukraine as ceasefire ends',at:t};assert.equal(firstReport(x,[{title:'Russia strikes Ukraine hours after Christmas ceasefire ends',at:t-10*H},{title:'Russia strikes Ukraine before ceasefire ends talks',at:t-60*H},{title:'Copper mine strike ends in Chile',at:t-12*H}]),t-10*H);
 assert.equal(firstReport(x,[{title:'Ukraine: 48-hour Christmas ceasefire with Russia ends',at:t-12*H}]),t,'the end of a ceasefire is not the first report of the strike');
 // A tanker hit off Saudi Arabia must not swallow a tanker hit near Hormuz.
 const saudi={title:'Tanker catches fire after projectile strike off Saudi Arabia: UK maritime agency',url:'https://c.com/1',at:t-3*H,role,outlets:2,sites:['c.com'],count:2,dated:3},mix=stories([p(saudi.title,'c.com',3),...rows],[saudi,...old],[],t);assert.deepEqual(mix.map(s=>s.title.slice(0,8)),['Two more','Tanker c']);
 assert.equal(ownTime({title:x.title,url:'https://z.com',at:t-40*H},[{title:'Russia strikes Ukraine as Christmas ceasefire ends',url:'https://y.com',at:t-9*H}]),t-9*H,'a wrong time can be undone');
 const late=present([{id:'a',track:'security',role:'Security coverage',title:x.title,remarks:'',releasedAt:t,url:'https://a.com'}],[{id:'a',releasedAt:t-10*H,remarks:''}]);assert.equal(late[0].releasedAt,t-10*H,'a stored report takes the corrected time');
 const v=(id,score,h,o={})=>({id,title:id,posted:Date.now()-h*H,impact:{score,level:'Major',why:''},...o});assert.ok(weight(v('a',95,24))<weight(v('b',60,1)));assert.equal(age(v('n',20,30,{ends:Date.now()+H})),0,'a notice in force is not old news');
 assert.deepEqual(priorities([v('old',95,24),v('new',60,1)]).map(x=>x.id),['new','old']);
});
test('old news is not traded, and weekends do not count as time for markets to react',()=>{
 const fri=Date.parse('2027-01-08T22:00Z');assert.ok(openHours(fri,Date.parse('2027-01-11T06:00Z'))<=9);assert.ok(openHours(Date.parse('2027-01-05T10:00Z'),Date.parse('2027-01-06T12:00Z'))>=24);
 const S=world(),end=ds.at(-1),t=Date.parse(end+'T20:00Z');for(const k of ['WTI','BRENT','DIESEL','JET','HEATING'])for(const [i,d] of ds.slice(-12).entries())S[k][d]*=1+.004*i;
 const go=h=>run({paper:null,prices:{series:S},state:{sources:{}},reports:[],pins:[{id:'p',title:'Houthi missile attack hits oil tanker in Red Sea',url:'https://x.org/p',pinnedAt:t,releasedAt:t-h*36e5,strength:5,links:[],source:{title:'Houthi missile attack hits oil tanker in Red Sea'}}],now:t}).paper;
 assert.equal(go(0).orders.length,1);const h=[...Array(200).keys()].find(h=>openHours(t-h*36e5,t)>=22),o=go(h);assert.ok(o.orders.every(x=>x.style==='fade'),'never followed, at most faded');
});
test('news alone never places a trade',()=>{
 const v={related:0,trend:0,supply:null,z3:0};assert.match(judge('BRENT',.9,v).no,/Only 0 of 2/);assert.equal(judge('BRENT',.8,{...v,related:.4,trend:.3}).no,'');assert.match(judge('BRENT',.8,{...v,related:.4,trend:.3,z3:2}).no,/already moved/);assert.match(judge('BRENT',.8,{...v,related:.4,trend:-.8}).no,/other way/);assert.match(judge('BRENT',.2,{...v,related:1,trend:1}).no,/too weak/);
});
test('orders fill at the next close, never with hindsight, and the money adds up',()=>{
 const S={WTI:{'2026-12-28':100,'2026-12-29':100,'2026-12-30':104,'2026-12-31':110,'2027-01-04':121}},o={id:'a',at:now,k:'WTI',dir:1,size:1000,stop:.1};
 const a=simulate([o],S,now);assert.equal(a.closed.length,1);const t=a.closed[0];assert.equal(t.entryDate,'2026-12-29');assert.equal(t.exitDate,'2027-01-04');assert.equal(t.why,'Reached twice the risk');assert.ok(Math.abs(t.pnl-(210-1-1.21))<1e-9);assert.ok(Math.abs(a.equity-(10000+t.pnl))<1e-9);
 const s=simulate([{...o,dir:-1}],S,now).closed[0];assert.equal(s.why,'Stop loss');assert.equal(s.exitDate,'2026-12-31');assert.ok(Math.abs(s.pnl-(-100-1-1.1))<1e-9);
 assert.equal(simulate([{...o,at:Date.parse('2027-01-05T12:00Z')}],S,now).waiting.length,1);
 const late=simulate([o],{WTI:{'2026-12-28':100}},now);assert.equal(late.waiting.length,1);assert.equal(late.equity,10000);
});
test('a full pass trades a confirmed story once, logs skips and survives missing data',()=>{
 const S=world(),end=ds.at(-1),t=Date.parse(end+'T20:00Z');for(const k of ['WTI','BRENT','DIESEL','JET','HEATING'])for(const [i,d] of ds.slice(-12).entries())S[k][d]*=1+.004*i; // steady rise, no jump
 const pin=(id,title)=>({id,title,url:'https://x.org/'+id,pinnedAt:t,releasedAt:t,strength:5,links:[],source:{title}}),args={prices:{series:S},state:{sources:{}},reports:[],pins:[pin('p','Houthi missile attack hits oil tanker in Red Sea'),pin('q','Korea Coast Guard Responds After Tankers Collide')],now:t};
 const a=run({paper:null,...args});assert.equal(a.paper.orders.length,1);assert.ok(['BRENT','DIESEL','JET','WTI'].includes(a.paper.orders[0].k));assert.ok(a.paper.orders[0].size<=2500);assert.ok(a.paper.log.some(l=>l.id==='q'&&/weak/.test(l.no)));
 const b=run({paper:a.paper,...args,now:t+3*60000});assert.equal(b.paper.orders.length,1,'the same story is not traded twice');assert.equal(b.paper.log.length,a.paper.log.length,'nothing is judged again until prices change');
 assert.equal(b.market.waiting.length,1);assert.equal(b.market.companies.length,4);assert.ok(b.market.companies.every(c=>c.parts.length));
 const e=run({paper:null,prices:{},state:{},reports:[],pins:args.pins,now:t});assert.equal(e.market.equity,10000);assert.equal(e.market.views.length,0);
 const n=newsCheck([{id:'z',k:'WTI',dir:1,at:now}],{WTI:{'2026-12-29':100,'2026-12-30':101}});assert.equal(n.rows[0].after[1],1);assert.equal(n.by[0].right,1);assert.equal(n.by[1].n,0);
});
test('metrics match textbook values and stay blank until there is enough data',()=>{
 const start=rules.start,r=[.01,-.005,.007,.002,-.012,.004,.009,-.003,.001,.006,-.008,.011,.003,-.002,.005,-.006,.008,.002,-.004,.007,.003,-.001];let v=start;const c=r.map((x,i)=>({d:bd('2027-01-04',22)[i],v:v*=1+x,g:.2}));
 const T=[{pnl:120,ret:.05,R:1.2,size:1000,days:5,best:.06,worst:-.01,dir:1,k:'WTI',scene:'a',why:'x'},{pnl:-60,ret:-.03,R:-.6,size:1000,days:3,best:.01,worst:-.04,dir:-1,k:'BRENT',scene:'a',why:'y'},{pnl:90,ret:.04,R:.9,size:1000,days:7,best:.05,worst:-.02,dir:1,k:'WTI',scene:'b',why:'x'}];
 const spx={};let p=7000;c.forEach((x,i)=>{p*=1+(i?r[i]*.5+.0005:0);spx[x.d]=p});
 const m=score({curve:c,closed:T,open:[],equity:v,costs:3},{SPX:spx},rules);
 assert.equal(m.reward.sharpe,EXPECT.sharpe);assert.equal(m.reward.sortino,EXPECT.sortino);assert.equal(m.risk.vol,EXPECT.vol);assert.equal(m.risk.maxDrawdown,EXPECT.mdd);assert.equal(m.risk.skew,EXPECT.skew);assert.equal(m.risk.kurtosis,EXPECT.kurt);assert.equal(m.market.beta,EXPECT.beta);assert.equal(m.reward.psr,EXPECT.psr);
 assert.equal(m.trade.profitFactor,3.5);assert.equal(m.trade.payoff,1.75);assert.equal(m.trade.expectancy,50);assert.equal(m.trade.win,67);assert.equal(m.money.cagr,null);
 assert.equal(score({curve:c.slice(0,5),closed:[],open:[],equity:start,costs:0},{},rules).reward.sharpe,null);
 assert.deepEqual(drawdown([100,110,99,105,120]),{max:99/110-1,long:2,now:0});
 assert.ok(Math.abs(luck([1,1,1,1,1])-1/32)<.012,'five straight wins happen by luck about 3% of the time');
});
