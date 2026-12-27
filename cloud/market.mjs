// Paper trading only: pretend money, fixed public rules, no broker, no orders, no advice. AGPL-3.0-only.
import fs from 'node:fs';
import {seaMine,traits} from './pins.mjs';
import {decided} from './voices.mjs';
import {score} from './metrics.mjs';
const day=864e5,clamp=(x,a=-1,b=1)=>Math.max(a,Math.min(b,x)),sum=a=>a.reduce((x,y)=>x+y,0),mean=a=>a.length?sum(a)/a.length:0,sd=a=>{if(a.length<2)return 0;const m=mean(a);return Math.sqrt(sum(a.map(x=>(x-m)**2))/(a.length-1))};
export const nyDate=t=>new Date(t).toLocaleDateString('en-CA',{timeZone:'America/New_York'});
export const rules={start:10000,risk:.01,cap:.25,gross:1,oil:.5,money:.5,cost:.001,hold:15,stop:3,enter:.35,maxOpen:6,fresh:8,fadeAt:1.5,fadeHold:7,fadeRisk:.005,fadeEnter:.25};
const oil=['WTI','BRENT','GASOLINE','DIESEL','HEATING','JET'];
// What an experienced trader would look at next to each market, the direction it normally pulls, and why.
export const book={
 WTI:{name:'US crude oil (WTI)',unit:'$/barrel',drivers:{BRENT:[1,'World crude price. The two are close substitutes.'],GASOLINE:[1,'Refiners buy more crude when gasoline sells well.'],DIESEL:[1,'Diesel is the other half of refinery demand.'],USD:[-1,'Oil is priced in dollars, so a stronger dollar makes it dearer abroad.'],TREASURY:[-1,'Falling bonds often mean stronger growth or inflation expectations.']},stocks:{WCESTUS1:-1,W_EPC0_SAX_YCUOK_MBBL:-1},passages:.5},
 BRENT:{name:'World crude oil (Brent)',unit:'$/barrel',drivers:{WTI:[1,'US crude. A wide gap pulls exports one way or the other.'],DIESEL:[1,'Diesel demand supports crude demand.'],JET:[1,'Air travel demand.'],USD:[-1,'Oil is priced in dollars.'],TREASURY:[-1,'Growth and inflation expectations.']},stocks:{WCESTUS1:-.5},passages:1},
 GASOLINE:{name:'Gasoline (Gulf Coast)',unit:'$/gallon',drivers:{WTI:[1,'Crude is the main cost of making gasoline.'],BRENT:[1,'Sets the price of imported fuel.'],DIESEL:[1,'Made in the same refineries, so outages hit both.'],USD:[-1,'Dollar pricing.']},stocks:{WGTSTUS1:-1}},
 DIESEL:{name:'Diesel (Gulf Coast)',unit:'$/gallon',drivers:{BRENT:[1,'Crude is the main input.'],HEATING:[1,'Nearly the same fuel.'],JET:[1,'Competes for the same part of the barrel.'],NATGAS:[1,'Plants can switch to diesel when gas is dear.'],USD:[-1,'Dollar pricing.']},stocks:{WDISTUS1:-1},passages:.5},
 HEATING:{name:'Heating oil (New York)',unit:'$/gallon',drivers:{BRENT:[1,'Crude is the main input.'],DIESEL:[1,'Nearly the same fuel.'],NATGAS:[1,'The rival heating fuel.'],PROPANE:[1,'Another heating fuel, moved by the same cold.']},stocks:{WDISTUS1:-1}},
 JET:{name:'Jet fuel (Gulf Coast)',unit:'$/gallon',drivers:{BRENT:[1,'Crude is the main input.'],DIESEL:[1,'Competes for the same part of the barrel.'],USD:[-1,'Dollar pricing.']},stocks:{WDISTUS1:-.5},passages:.5},
 PROPANE:{name:'Propane (Texas)',unit:'$/gallon',drivers:{NATGAS:[1,'Produced alongside natural gas and used for heat.'],WTI:[1,'Competes with oil products in plastics.'],HEATING:[1,'Moved by the same cold weather.']},stocks:{}},
 NATGAS:{name:'Natural gas (Henry Hub)',unit:'$/million Btu',drivers:{PROPANE:[1,'Shares supply and heating demand.'],HEATING:[1,'The rival heating fuel.'],WTI:[1,'Oil wells also produce gas, so this link can flip.']},stocks:{}},
 TREASURY:{name:'10-year US Treasury',unit:'index',drivers:{BRENT:[-1,'Dearer oil lifts inflation, which hurts bonds.'],USD:[-1,'Both react to interest rate expectations.'],SPX:[-1,'Money moves to bonds when stocks fall.']},stocks:{}},
 USD:{name:'US dollar (six-currency basket)',unit:'index',drivers:{TREASURY:[-1,'Higher US yields attract money into dollars.'],BRENT:[-1,'Oil and the dollar usually move opposite ways.'],SPX:[-1,'The dollar often gains when investors are nervous.']},stocks:{}}};
// Currencies, metals, food and wood. A currency's usual pulls are listed first and measured links decide how much they count.
const cur=(name,unit,drivers)=>({name,unit,group:'Currencies',drivers,stocks:{}}),bonds=[1,'Falling US yields make other currencies more attractive.'],usd=[-1,'It is priced against the dollar.'],costs=[-1,'It buys most of its oil abroad.'],sells=[1,'It earns a lot from oil.'];
Object.assign(book,{
 EUR:cur('Euro','$/euro',{GBP:[1,'The two trade closely.'],TREASURY:bonds,NATGAS:[-1,'Europe imports much of its gas.']}),GBP:cur('British pound','$/pound',{EUR:[1,'The two trade closely.'],TREASURY:bonds}),
 JPY:cur('Japanese yen','$/100 yen',{TREASURY:[1,'The yen gains when US yields fall.'],BRENT:costs}),CNY:cur('Chinese yuan','$/yuan',{USD:usd,KRW:[1,'Asian currencies tend to move together.']}),
 KRW:cur('South Korean won','$/1,000 won',{USD:usd,CNY:[1,'China is its largest customer.'],BRENT:costs}),INR:cur('Indian rupee','$/100 rupees',{USD:usd,BRENT:costs}),IDR:cur('Indonesian rupiah','$/10,000 rupiah',{USD:usd,CNY:[1,'China buys much of its metal and coal.']}),
 AUD:cur('Australian dollar','$/A$',{CNY:[1,'China buys most of its iron ore.'],EUR:[1,'Broad dollar moves.'],TREASURY:bonds}),CAD:cur('Canadian dollar','$/C$',{WTI:sells,AUD:[1,'Another commodity currency.']}),
 BRL:cur('Brazilian real','$/real',{USD:usd,BRENT:sells,MXN:[1,'Latin American currencies often move together.']}),MXN:cur('Mexican peso','$/peso',{USD:usd,CAD:[1,'Both depend on US trade.'],WTI:sells}),ZAR:cur('South African rand','$/rand',{USD:usd,AUD:[1,'Both sell metals.']}),
 TRY:cur('Turkish lira','$/lira',{USD:usd,BRENT:costs}),ILS:cur('Israeli shekel','$/shekel',{USD:usd,EUR:[1,'Broad dollar moves.']}),
 METALS:{name:'Metals price index',unit:'index',group:'Metals and food',weekly:true,drivers:{USD:[-1,'Metals are priced in dollars.'],AUD:[1,'Australia is a top metal exporter.'],BRENT:[1,'Both follow world growth.'],CNY:[1,'China uses about half the world\'s metal.']},stocks:{}},
 FOOD:{name:'Farm price index',unit:'index',group:'Metals and food',weekly:true,drivers:{USD:[-1,'Crops are priced in dollars.'],BRENT:[1,'Fuel, and crops turned into fuel.'],NATGAS:[1,'Gas is the main cost of fertilizer.'],BRL:[1,'A weak real pushes Brazilian farmers to sell more.']},stocks:{}},
 WOOD:{name:'Wood price index',unit:'index',group:'Metals and food',weekly:true,drivers:{TREASURY:[1,'Lower rates help home building.'],CAD:[1,'Canada is the largest exporter.']},stocks:{}}});
for(const [k,b] of Object.entries(book))b.group??=['TREASURY','USD'].includes(k)?'Dollar and bonds':'Energy';
export const label=k=>book[k]?.name||{SPX:'S&P 500'}[k]||k;
// Company groups are judged but never traded, because no free source without a signup allows their prices to be read automatically.
const groups={
 'Tanker companies':{note:'Earn more when ships sail farther or are scarce. Fuel, interest and war-risk insurance eat into it.',parts:v=>[
  ['Tankers through key passages',v.passages==null?null:-v.passages,'Fewer passing often means longer detours, which ties up ships and lifts rates. It can also mean less cargo.'],['Ship fuel cost',-(v.z.HEATING??0),'Fuel is a ship\'s biggest running cost. Heating oil stands in for ship fuel here.'],['Crude price',v.z.BRENT==null?null:-.5*v.z.BRENT,'Dearer crude can slow demand for shipments. The link is weak and can flip when tension is the cause.'],['Refinery demand',v.crack,'Good refinery profits mean more crude gets shipped.'],['US crude stocks',v.crude==null?null:-.5*v.crude,'Low stocks need refilling, often by sea.'],['Interest rates',.5*(v.z.TREASURY??0),'Shipowners borrow heavily, so falling rates help.'],['Threats to shipping',v.threat,'Danger near passages lifts rates and also insurance and risk to crews.']]},
 'Airlines':{note:'Fuel is one of their largest costs, and disruption costs them fares.',parts:v=>[['Jet fuel cost',v.z.JET==null?null:-v.z.JET,'Dearer fuel cuts profit until fares catch up.'],['Crude trend',v.z.BRENT==null?null:-.5*v.z.BRENT,'Leads jet fuel.'],['Airport and airspace disruption',-v.air,'Delays and closures add cost and refunds.'],['Interest rates',.3*(v.z.TREASURY??0),'Planes are bought with debt.']]},
 'Oil refiners':{note:'Live on the gap between fuel prices and crude, called the crack spread.',parts:v=>[['Crack spread (3-2-1)',v.crack,'The profit on turning three barrels of crude into two of gasoline and one of diesel.'],['Gasoline stocks',v.gas==null?null:-v.gas,'Low stocks support fuel prices.'],['Diesel stocks',v.dist==null?null:-v.dist,'Low stocks support fuel prices.'],['Crude cost',v.z.WTI==null?null:-.3*v.z.WTI,'A fast crude rise squeezes the gap.']]},
 'Oil producers':{note:'Earn the price of crude minus fairly fixed costs.',parts:v=>[['Crude price',v.z.WTI??null,'Most of their revenue.'],['US crude stocks',v.crude==null?null:-v.crude,'Falling stocks point to tight supply.'],['Natural gas price',v.z.NATGAS==null?null:.3*v.z.NATGAS,'Many wells sell both.'],['Dollar',v.z.USD==null?null:-.3*v.z.USD,'A stronger dollar weighs on oil.']]}};
const days=o=>Object.keys(o||{}).sort();
export const last=o=>{const d=days(o).at(-1);return d&&{d,v:o[d]}};
function returns(o,to){const ds=days(o).filter(d=>!to||d<=to),r={},gap=ds.length>2&&(Date.parse(ds.at(-1))-Date.parse(ds[0]))/(ds.length-1)>4*day?10:6;for(let i=1;i<ds.length;i++)if(Date.parse(ds[i])-Date.parse(ds[i-1])<=gap*day)r[ds[i]]=Math.log(o[ds[i]]/o[ds[i-1]]);return r}
const move=(o,n)=>{const ds=days(o);return ds.length>n?Math.log(o[ds.at(-1)]/o[ds.at(-1-n)]):null},vol=(o,n=20)=>sd(Object.values(returns(o)).slice(-n));
const zmove=(o,n)=>{const m=move(o,n),v=vol(o,60);return m==null||!v?null:m/(v*Math.sqrt(n))};
// Small ridge regression: how much each related market has really moved with this one lately, all judged together.
export function fit(y,xs,n=120){
 const ks=Object.keys(xs),ds=Object.keys(y).filter(d=>ks.every(k=>xs[k][d]!=null)).sort().slice(-n);if(ds.length<40||!ks.length)return null;
 const Y=ds.map(d=>y[d]),sy=sd(Y),my=mean(Y),X=ks.map(k=>{const v=ds.map(d=>xs[k][d]),m=mean(v),s=sd(v)||1;return {m,s,v:v.map(x=>(x-m)/s)}}),p=ks.length,lam=.02*ds.length;
 const A=X.map((a,i)=>[...X.map((b,j)=>sum(a.v.map((x,t)=>x*b.v[t]))+(i===j?lam:0)),...X.map((_,j)=>+(i===j))]),b=X.map(a=>sum(a.v.map((x,t)=>x*(Y[t]-my))));
 for(let i=0;i<p;i++){let q=i;for(let r=i+1;r<p;r++)if(Math.abs(A[r][i])>Math.abs(A[q][i]))q=r;[A[i],A[q]]=[A[q],A[i]];const f=A[i][i];for(let c=0;c<2*p;c++)A[i][c]/=f;for(let r=0;r<p;r++)if(r!==i){const g=A[r][i];for(let c=0;c<2*p;c++)A[r][c]-=g*A[i][c]}}
 const inv=A.map(r=>r.slice(p)),w=inv.map(r=>sum(r.map((v,j)=>v*b[j]))),err=Y.map((v,t)=>v-my-sum(w.map((c,j)=>c*X[j].v[t]))),s2=sum(err.map(e=>e*e))/Math.max(1,ds.length-p-1),tot=sum(Y.map(v=>(v-my)**2));
 return {n:ds.length,r2:tot?Math.max(0,1-sum(err.map(e=>e*e))/tot):0,left:Math.sqrt(s2),by:Object.fromEntries(ks.map((k,i)=>[k,{beta:w[i]/X[i].s,t:w[i]/Math.sqrt(s2*inv[i][i]),corr:sum(X[i].v.map((x,t)=>x*(Y[t]-my)))/((ds.length-1)*sy)}]))};
}
// The full picture for one market, from prices known now.
export function study(k,S,ctx={}){
 const b=book[k],me=S[k],l=last(me);if(!l||days(me).length<60)return null;
 // A weekly market is compared with the other markets on its own dates, so a week is never set against a day.
 const W5=b.weekly?1:5,W20=b.weekly?4:20,W3=b.weekly?1:3;if(b.weekly){const on=days(me),fit={};for(const d of Object.keys(b.drivers)){const all=days(S[d]||{});let i=0,v=null,vd='';fit[d]={};for(const x of on){while(i<all.length&&all[i]<=x){vd=all[i];v=S[d][vd];i++}if(v!=null&&Date.parse(x)-Date.parse(vd)<=6*day)fit[d][x]=v}}S={...S,...fit}}
 const drivers=Object.keys(b.drivers).filter(d=>days(S[d]).length>=60),f=fit(returns(me),Object.fromEntries(drivers.map(d=>[d,returns(S[d])]))),rows=[];
 for(const d of drivers){
  const [usual,why]=b.drivers[d],m=f?.by[d],c=m?.corr??0,seen=Math.abs(c)>=.15?Math.sign(c):0,sign=seen||usual,z=zmove(S[d],W5);if(z==null)continue;
  // When recent behaviour disagrees with the textbook, trust it less instead of picking a side.
  const weight=(seen?Math.min(1,Math.abs(c)+.2):.25)*(seen&&seen!==usual?.5:1);
  rows.push({k:d,name:label(d),why,move:+(100*(Math.exp(move(S[d],W5))-1)).toFixed(1),corr:+c.toFixed(2),beta:m&&+m.beta.toFixed(2),t:m&&+m.t.toFixed(1),usual,seen,pull:+clamp(sign*z/1.5).toFixed(2),weight:+weight.toFixed(2)});
 }
 // If these markets barely explain this one's daily moves, their opinion is scaled down with them.
 const W=sum(rows.map(r=>r.weight)),trust=Math.min(1,(f?.r2??0)/.15),related=W?trust*sum(rows.map(r=>r.pull*r.weight))/W:0,z20=zmove(me,W20),trend=clamp((z20??0)/1.5),facts=[];
 for(const [code,sg] of Object.entries(b.stocks||{})){const x=ctx.stocks?.[code];if(x?.surprise!=null)facts.push({name:x.name+' stocks',value:(x.delta>0?'+':'')+(x.delta/1000).toFixed(1)+'M barrels this week, usual '+(x.usual>0?'+':'')+(x.usual/1000).toFixed(1)+'M',pull:+clamp(sg*x.surprise/2).toFixed(2)})}
 if(b.passages&&ctx.passages!=null)facts.push({name:'Tankers through key passages',value:(ctx.change>0?'+':'')+ctx.change+'% against the week before',pull:+clamp(-b.passages*ctx.passages).toFixed(2)});
 const supply=facts.length?mean(facts.map(x=>x.pull)):null,got=move(me,W5),implied=f?sum(Object.entries(f.by).map(([d,m])=>m.beta*(move(S[d],W5)??0))):null;
 return {k,name:b.name,unit:b.unit,spark:days(me).slice(-60).map(d=>+me[d].toPrecision(5)),price:l.v,date:l.d,day:pc(move(me,1)),week:pc(got),month:pc(move(me,W20)),vol:+(100*vol(me)*Math.sqrt(b.weekly?52:252)).toFixed(0),sigma:vol(me,60)||vol(me),z3:zmove(me,W3),group:b.group,weekly:!!b.weekly,drivers:rows,facts,r2:f&&+f.r2.toFixed(2),gap:implied==null?null:pc(got-implied),related:+related.toFixed(2),trend:+trend.toFixed(2),supply:supply==null?null:+supply.toFixed(2)};
}
const pc=x=>x==null?null:+(100*(Math.exp(x)-1)).toFixed(1);
export const coin={'European Union':'EUR',Germany:'EUR',France:'EUR',Italy:'EUR',Spain:'EUR',Netherlands:'EUR',UK:'GBP',Japan:'JPY',China:'CNY','South Korea':'KRW',India:'INR',Indonesia:'IDR',Australia:'AUD',Canada:'CAD',Brazil:'BRL',Mexico:'MXN','South Africa':'ZAR',Turkey:'TRY',Israel:'ILS'};
const money1=names=>names.find(n=>coin[n]),bankOf=[['USD',/\b(?:Federal Reserve|US Fed|Fed (?:cuts|raises|hikes|lowers)|FOMC)\b|^Fed\b/],['European Union',/\bECB\b|European Central Bank/],['UK',/Bank of England|\bBoE\b/],['Japan',/Bank of Japan|\bBOJ\b/i],['Australia',/Reserve Bank of Australia|\bRBA\b/],['Canada',/Bank of Canada/],['India',/Reserve Bank of India|\bRBI\b/],['South Korea',/Bank of Korea/],['Indonesia',/Bank Indonesia/],['Mexico',/Banxico|Bank of Mexico/],['Turkey',/Turk\w*.*central bank|central bank.*Turk/i],['Brazil',/Brazil\w*.*central bank|central bank.*Brazil|Copom/i],['China',/People.s Bank of China|\bPBOC\b/i],['South Africa',/South Africa\w* Reserve Bank|\bSARB\b/],['Israel',/Bank of Israel/]];
// Which central bank moved its rate, and which way. A hold or an unclear headline returns nothing.
function rateMove(t){if(!/\b(?:rates?|basis points|bps)\b/i.test(t)||/\b(?:holds?|unchanged|maintain\w*|steady|could|may|might|expected|likely|pause\w*|bets?|hopes?)\b/i.test(t))return null;const up=/\b(?:raises?|raised|hikes?|hiked|increases?|lifts?)\b/i.test(t),down=/\b(?:cuts?|lowers?|lowered|reduces?|reduced|trims?|slashes)\b/i.test(t);if(up===down)return null;const who=bankOf.find(([,re])=>re.test(t))?.[0];return who?{up,who}:null}
// Turns a story into which markets it should move and why. Unclear or conflicting stories return no direction.
const gulf=new Set(['Strait of Hormuz','Red Sea','Suez Canal','Houthis','Yemen','Iran','Iraq','Saudi Arabia','UAE','Qatar']),easing=/\b(?:ceasefire|truce|peace deal|reopen\w*|resum\w+|restor\w+|lifts?|lifted|eases?|completed|released|called off|averted|struck down|strikes? down|overturn\w*|paus\w+|withdraw\w*|scrap\w*|rolls? back|exempt\w*)\b/i,
 // "Strikes as ceasefire ends" is the opposite of a ceasefire, and "before the next ceasefire" is not one either.
 broken=/\b(?:ceasefire|truce|peace (?:deal|talks|plan))\b[^.]{0,24}\b(?:ends?|ended|over|collaps\w+|breaks?|broke\w*|expir\w+|fail\w*|violat\w+|falters?)\b|\b(?:ends?|ended|breaks?|broke|breach\w*|violat\w+|rejects?|ahead of|before|despite|without)\b[^.]{0,24}\b(?:ceasefire|truce|peace (?:deal|talks|plan))\b/i;
export function shock(r){
 const t=r.title||'',{names,subjects,kinds}=traits(r),has=k=>kinds.includes(k),sub=k=>subjects.includes(k),hot=has('attack')||has('closure')||/\b(?:block(?:ed|ade)|sanction\w*|embargo)\b/i.test(t),out=(scene,why,m)=>({scene,why,m});let s=null;
 const calm=/\b(?:rules? out|no (?:immediate )?plans? (?:to|for)|calls? off|called off)\b[^.]{0,40}\b(?:strik\w+|attack\w*|military action|action|war|invasion)\b/i.test(t),peace=/\b(?:agree\w*|sign\w*|reach\w*|announc\w*|accept\w*|begins?|holds?|holding|takes? effect)\b/i.test(t)&&/\b(?:ceasefire|truce|peace (?:deal|plan|agreement))\b/i.test(t)&&!broken.test(t)&&!has('attack');
 if((calm||peace)&&names.some(n=>gulf.has(n)))s={...out(calm?'Attack near oil producers ruled out':'Peace near oil producers','The fear of lost oil supply that was built into the price tends to fade.',{BRENT:-.6,WTI:-.55,DIESEL:-.45}),settled:true};
 else if(peace&&names.includes('Russia'))s={...out('Peace between Russia and Ukraine','It would ease fuel and gas worries in Europe. Past truces have often failed, so the effect is modest.',{DIESEL:-.45,BRENT:-.35,EUR:.35}),settled:true};
 else if(/\bopec\+?\b/i.test(t)&&/\b(?:cuts?|curbs?|reduc\w+|extend\w*)\b/i.test(t))s=out('Oil producers cutting output','Less supply usually lifts crude.',{BRENT:.7,WTI:.6});
 else if(/\bopec\+?\b/i.test(t)&&/\b(?:raises?|hikes?|boosts?|increas\w+|unwind\w*)\b/i.test(t))s=out('Oil producers raising output','More supply usually weighs on crude.',{BRENT:-.7,WTI:-.6});
 else if(rateMove(t)){const {up,who}=rateMove(t),c=who==='USD'?null:coin[who];if(who==='USD')s=out(up?'US rates going up':'US rates going down','Higher US rates usually lift the dollar and hurt bonds, and lower rates do the reverse. A decision everyone expected is often in the price already.',{USD:up?.5:-.5,TREASURY:up?-.5:.5});else if(c)s=out(who+' interest rates going '+(up?'up':'down'),'Higher rates usually strengthen a currency. A decision everyone expected is often in the price already.',{[c]:up?.55:-.55})}
 else if(/\b(?:debt default|defaults? on|devalu\w+|capital controls|currency crisis|credit rating (?:cut|downgrade)|(?:cuts?|downgrad\w+)[^.]{0,30}(?:sovereign|credit rating))\b/i.test(t)&&money1(names))s=out('Financial trouble in '+money1(names),'Investors usually leave a currency when a country cannot pay or changes its peg.',{[coin[money1(names)]]:-.65});
 else if(/\b(?:coup|martial law|state of emergency)\b/i.test(t)&&money1(names))s=out('Political shock in '+money1(names),'Sudden political risk usually weakens the currency.',{[coin[money1(names)]]:-.5});
 else if(/\bsanctions?\b/i.test(t)&&/\b(?:oil|crude|tankers?|refiner\w+)\b/i.test(t)&&!/\b(?:lift|ease|waive|remov)\w*/i.test(t))s=out('Sanctions on oil','Buyers have to look elsewhere, which tightens supply.',{BRENT:.55,DIESEL:.45,WTI:.4});
 else if(/\btariffs?\b/i.test(t)&&/\b(?:impos\w+|rais\w+|hik\w+|doubl\w+|announc\w+|new)\b/i.test(t)&&/\b(?:US|U\.S\.|Trump|Washington|American)\b/.test(t)&&money1(names))s=out('US tariffs on '+money1(names),'Selling less to the US usually weakens the other currency.',{[coin[money1(names)]]:-.5});
 else if(!seaMine(t)&&/\b(?:copper|nickel|iron ore|alumin(?:i)?um|bauxite|alumina|zinc|tin|steel|cobalt|lithium|smelters?|mines?|miners)\b/i.test(t)&&/\b(?:strikes?|walkout|halt\w*|suspend\w*|shut\w*|clos\w+|collaps\w+|export (?:ban|curbs|quota)|bans? .*exports?|nationali[sz]\w*|force majeure|output cuts?|cuts? output|flood\w*)\b/i.test(t))s=out('Metal supply trouble','Less metal reaches buyers. One mine is a small part of a broad index, so the effect is mild.',{METALS:/export (?:ban|curbs)|bans? .*exports?|nationali/i.test(t)?.5:.4});
 else if(/\b(?:wheat|corn|maize|soy\w*|rice|palm oil|grains?|crops?|harvests?|fertili[sz]ers?|sugar|coffee|cocoa)\b/i.test(t)&&/\b(?:drought|frost|flood\w*|export (?:ban|curbs)|bans? .*exports?|shortages?|fail\w*|blight|outbreak|slump\w*|poor harvest)\b/i.test(t))s=out('Food supply trouble','A smaller harvest or an export ban leaves less for importers.',{FOOD:/export (?:ban|curbs)|bans? .*exports?/i.test(t)?.55:.45});
 else if(/\b(?:wheat|corn|maize|soy\w*|rice|grains?|harvests?|crops?)\b/i.test(t)&&/\b(?:record|bumper)\b/i.test(t)&&/\b(?:harvest|crop|output|production)\b/i.test(t))s=out('Large harvest','More supply usually weighs on prices.',{FOOD:-.45});
 else if(/\b(?:airspace (?:violat\w+|incursion|breach\w*)|(?:violat\w+|enter\w*|breach\w*|cross\w*) (?:\w+ ){0,3}airspace|troops|invasion|incursion)\b/i.test(t)&&names.includes('Russia')&&names.some(n=>['Finland','Poland','Estonia','Latvia','Lithuania','Romania','Norway','Sweden','Germany','Denmark'].includes(n)))s=out('Russia and a NATO country','Tension on NATO\'s border tends to weaken the euro and lift gas and fuel prices. Markets often ignore single incidents.',{EUR:-.35,DIESEL:.3,BRENT:.25});
 else if(/\brefiner/i.test(t)&&(hot||has('accident')||/outage/i.test(t)))s=out('Refinery trouble','Less fuel gets made, so gasoline and diesel tend to gain more than crude.',{GASOLINE:.7,DIESEL:.7,HEATING:.5,WTI:-.2});
 else if(/\b(?:hurricane)\b/i.test(t)&&names.some(n=>['United States','Mexico'].includes(n)))s=out('Hurricane near US oil country','Gulf Coast refineries and platforms may shut.',{GASOLINE:.7,DIESEL:.5,WTI:.3});
 else if(/\b(?:pipelines?|oil ?fields?|oil (?:terminal|exports?|facility|facilities|depot)|gas (?:field|terminal|exports?))\b/i.test(t)&&(hot||has('accident')||/outage|leak/i.test(t)))s=/\b(?:gas|lng)\b/i.test(t)&&!/\boil\b/i.test(t)?out('Gas supply trouble','US gas reacts mainly to North American supply.',{NATGAS:names.some(n=>['United States','Canada','Mexico'].includes(n))?.6:.2}):out('Oil supply trouble','Barrels may be delayed or lost.',{BRENT:.65,WTI:.55,DIESEL:.4});
 else if(hot&&names.some(n=>gulf.has(n))&&(sub('ships')||sub('energy')))s=out('Threat to Middle East oil shipping','A large share of the world\'s oil leaves by these waters, so danger there adds a risk premium.',{BRENT:.8,DIESEL:.65,JET:.6,WTI:.6});
 else if(hot&&names.some(n=>['Russia','Black Sea'].includes(n))&&(sub('ships')||sub('energy')))s=out('Threat to Russian or Black Sea energy','Russia is a big seller of crude and diesel.',{DIESEL:.65,HEATING:.6,BRENT:.55});
 else if(has('severe weather')&&names.includes('United States')&&/\b(?:winter|snow\w*|blizzard|freez\w*|cold|arctic|polar|ice|storm)\b/i.test(t)&&[10,11,0,1,2].includes(new Date(r.releasedAt).getUTCMonth()))s=out('US winter storm','Cold lifts heating demand and can freeze wells. Grounded flights use less jet fuel.',{NATGAS:.6,PROPANE:.55,HEATING:.5,JET:-.2});
 else if(hot&&sub('aviation'))s=out('Air travel disruption','Fewer flights burn less jet fuel, but one airport is tiny next to world demand.',{JET:-.15});
 else if(has('accident')&&sub('ships'))s=out('Single ship accident','One accident rarely moves a world market.',{BRENT:.15});
 else if(hot&&names.some(n=>gulf.has(n)||n==='Russia'))s=out('Conflict near oil producers','No oil or shipping link is stated, so the effect is unclear.',{BRENT:.25});
 if(!s)return null;
 if(!s.settled&&easing.test(t)&&!broken.test(t))s=hot&&(has('attack')||/strike/i.test(t))?{...s,m:Object.fromEntries(Object.keys(s.m).map(k=>[k,0])),mixed:true,why:'The story points both ways, so no direction is taken.'}:out(s.scene+' easing','The trouble looks to be ending, which tends to reverse the usual effect.',Object.fromEntries(Object.entries(s.m).map(([k,v])=>[k,-v*.7])));
 // Talk is not action: words from a leader count half until a step is taken. One side's claim counts a bit less than a confirmed event.
 const talk=/^Leader /.test(r.role||'')&&!decided(t),claim=/\b(?:claims?|says?|accuses?|alleg\w+)\b/i.test(t);if(talk||claim)s={...s,m:Object.fromEntries(Object.entries(s.m).map(([k,v])=>[k,v*(talk?.5:.85)])),why:s.why+(talk?' This is a statement, not a decision, so it counts half.':' One side says so, so it counts a little less.')};
 return s;
}
// News, related markets, trend and supply each get a say. News alone is never enough.
export function judge(k,impact,v){
 const dir=Math.sign(impact),parts=[['News',impact,.4],['Related markets',v.related,.25],['Trend',v.trend,.15],...(v.supply==null?[]:[['Supply data',v.supply,.2]])],W=sum(parts.map(p=>p[2]));
 const ran=v.z3==null?0:Math.max(0,dir*v.z3-rules.fadeAt),total=clamp(sum(parts.map(p=>p[1]*p[2]))/W-dir*Math.min(.3,ran*.2)),others=parts.slice(1),agree=others.filter(p=>dir*p[1]>=.15).length,against=others.filter(p=>dir*p[1]<=-.5);
 let no='';
 if(Math.abs(impact)<.4)no='The news is too weak or unclear for this market.';
 else if(ran>0)no='The price already moved unusually far in that direction.';
 else if(against.length)no=against.map(p=>p[0]).join(' and ')+' point'+(against.length>1?'':'s')+' strongly the other way.';
 else if(agree<2)no='Only '+agree+' of '+others.length+' other checks agree. It needs 2.';
 else if(dir*total<rules.enter)no='The combined score is too low.';
 return {k,dir,total:+total.toFixed(2),parts:parts.map(([n,x])=>({n,v:+(+x).toFixed(2)})),no,priced:Math.abs(impact)>=.4&&ran>0};
}
// How this market behaved after past moves this sharp: how often it came back over the next five days, and by how much after costs. Uses only prices already published.
export function reversals(o,R=rules){
 const ds=days(o),x=ds.map(d=>Math.log(o[d])),r=x.map((v,i)=>i?v-x[i-1]:0),out=[];
 for(let i=63;i+5<ds.length;i++){const s=sd(r.slice(i-60,i)),z=s?(x[i]-x[i-3])/(s*Math.sqrt(3)):0;if(Math.abs(z)<R.fadeAt)continue;out.push(-Math.sign(z)*(x[i+5]-x[i])-2*R.cost);i+=4}
 return {n:out.length,hit:out.length?out.filter(v=>v>0).length/out.length:0,avg:mean(out)};
}
// Mean reversion: the news is already in the price, so bet on part of the move coming back. dir is the way the news pushed the price.
export function fade(o,v,series,{seen=true,lasting=''}={},R=rules){
 const past=reversals(series,R),wk=v.sigma*Math.sqrt(v.weekly?1:5)*100,ran=Math.abs(move(series,v.weekly?1:3)),raw=[['Size of the move',clamp(o.dir*v.z3/3),.5],['Went further than related markets',v.gap==null||!wk?0:clamp(o.dir*v.gap/wk),.2],['Past moves like this came back',past.n?clamp((past.hit-.5)*5):0,.2],['Supply data',v.supply==null?0:clamp(-o.dir*v.supply),.1]],score=sum(raw.map(p=>p[1]*p[2]));
 let no='';
 if(!seen)no='The price ran before this news came out. It waits for prices that include the news.';
 else if(lasting)no='The news is priced in, but the lead sees a lasting cause ('+lasting+'), so it does not bet against the move.';
 else if(score<R.fadeEnter)no='The news is priced in, but the case for a pullback is too weak.';
 const weak=past.n<15||past.hit<.5||past.avg<=0; // The record of this market argues against it, so the bet is halved.
 return {k:o.k,dir:-o.dir,style:'fade',risk:R.fadeRisk*(weak?.5:1),weak,total:+(-o.dir*score).toFixed(2),parts:raw.map(([n,x])=>({n,v:+(-o.dir*x).toFixed(2)})),no,past:{n:past.n,hit:Math.round(past.hit*100),avg:+(100*past.avg).toFixed(1)},target:+Math.max(v.weekly?.015:Math.min(.015,v.sigma*2),ran/2).toFixed(4),hold:v.weekly?3:R.fadeHold};
}
// Replays every order against closing prices. Orders fill at the first close dated after the decision, so hindsight cannot leak in.
export function simulate(orders,S,start,now=Date.now(),R=rules){
 const mk=[...new Set(orders.map(o=>o.k))],from=nyDate(start),cal=[...new Set(['WTI','BRENT','USD','TREASURY',...mk].flatMap(k=>days(S[k]).filter(d=>d>from)))].sort(),open=[],closed=[],curve=[];
 let cash=R.start,costs=0;const px={},todo=orders.filter(o=>!o.cancel).sort((a,b)=>a.at-b.at);
 for(const d of cal){
  for(const p of [...open]){
   const v=S[p.k][d];if(v==null)continue;p.days++;px[p.k]=v;const r=p.dir*(v/p.entry-1);p.r=r;p.mark=v;p.markDate=d;p.best=Math.max(p.best,r);p.worst=Math.min(p.worst,r);
   const why=r<=-p.stop?'Stop loss':r>=(p.target||2*p.stop)?(p.target?'Came back as expected':'Reached twice the risk'):p.days>=(p.hold||R.hold)?'Time limit':p.quit&&d>nyDate(p.quit.at)?p.quit.why:'';
   if(why){const fee=p.size*(1+p.dir*r)*R.cost;cash+=p.size*r-fee;costs+=fee;open.splice(open.indexOf(p),1);closed.push({...p,exit:v,exitDate:d,why,pnl:p.size*r-fee-p.fee,ret:r-R.cost*2,R:(p.size*r-fee-p.fee)/(p.size*p.stop)})}
  }
  for(const o of [...todo]){const v=S[o.k][d];if(v==null||d<=nyDate(o.at))continue;todo.splice(todo.indexOf(o),1);const fee=o.size*R.cost;cash-=fee;costs+=fee;open.push({...o,entry:v,entryDate:d,mark:v,markDate:d,days:0,r:0,best:0,worst:0,fee})}
  curve.push({d,v:+(cash+sum(open.map(p=>p.size*p.r))).toFixed(2),g:+(sum(open.map(p=>p.size))/R.start).toFixed(3)});
 }
 return {open,closed,waiting:todo,curve,cash,costs,equity:cash+sum(open.map(p=>p.size*p.r))};
}
const holds=(sim,k)=>[...sim.open,...sim.waiting].filter(p=>p.k===k);
export function size(sim,k,sigma,R=rules,risk=R.risk){
 const stop=Math.max(.012,Math.min(.2,R.stop*sigma*Math.sqrt(3))),all=[...sim.open,...sim.waiting],gross=sum(all.map(p=>p.size)),oily=sum(all.filter(p=>oil.includes(p.k)).map(p=>p.size)),e=sim.equity,
  // Fourteen currencies are all priced against one dollar, so together they get one shared limit.
  fx=p=>book[p]?.group==='Currencies'||p==='USD',money=sum(all.filter(p=>fx(p.k)).map(p=>p.size));
 return {stop:+stop.toFixed(4),size:Math.floor(Math.max(0,Math.min(e*risk/stop,e*R.cap,e*R.gross-gross,oil.includes(k)?e*R.oil-oily:fx(k)?e*R.money-money:Infinity)))};
}
export function context(state,reports,pins,S,now=Date.now(),why=null){
 const brief=new Map((why?.open||[]).filter(p=>p.kind==='airports').flatMap(p=>p.members.map(m=>[m.id,p.lasting])));
 const src=k=>state.sources?.[k]?.value,stocks=Object.fromEntries(['WCESTUS1','W_EPC0_SAX_YCUOK_MBBL','WGTSTUS1','WDISTUS1'].map(k=>[k,src(k)]).filter(([,v])=>v&&now-Date.parse(v.day)<16*day)),ps=(src('transits')||[]).filter(p=>p.mean>=10&&p.change!=null&&now-Date.parse(p.day)<10*day),W=sum(ps.map(p=>p.mean)),change=W?Math.round(sum(ps.map(p=>p.change*p.mean))/W):null;
 const z=Object.fromEntries(Object.keys(book).map(k=>[k,S[k]?zmove(S[k],10):null]).filter(([,v])=>v!=null).map(([k,v])=>[k,clamp(v/1.5)]));
 const ds=days(S.WTI).filter(d=>S.GASOLINE?.[d]&&S.DIESEL?.[d]),cr=Object.fromEntries(ds.map(d=>[d,(2*42*S.GASOLINE[d]+42*S.DIESEL[d]-3*S.WTI[d])/3])),cv=ds.slice(-250).map(d=>cr[d]),crack=cv.length>60?clamp((cv.at(-1)-mean(cv))/(sd(cv)||1)/1.5):null;
 return {stocks,passages:change==null?null:clamp(change/40),change,z,crack,crackNow:cv.length?+cv.at(-1).toFixed(2):null,crude:stocks.WCESTUS1?.surprise!=null?clamp(stocks.WCESTUS1.surprise/2):null,gas:stocks.WGTSTUS1?.surprise!=null?clamp(stocks.WGTSTUS1.surprise/2):null,dist:stocks.WDISTUS1?.surprise!=null?clamp(stocks.WDISTUS1.surprise/2):null,threat:clamp(.35*pins.filter(p=>/Middle East oil shipping$|Black Sea energy$/.test(shock({...p.source,releasedAt:p.releasedAt})?.scene||'')).length),air:clamp(sum(reports.filter(r=>r.level==='important'&&(r.stop||r.delay>=60)).map(r=>brief.get(r.id)??1))/12)};
}
export function companies(ctx){return Object.entries(groups).map(([name,g])=>{const parts=g.parts(ctx).filter(p=>p[1]!=null).map(([n,v,why])=>({n,v:+clamp(v).toFixed(2),why})),t=parts.length?sum(parts.map(p=>p.v))/parts.length:0;return {name,note:g.note,score:+t.toFixed(2),view:Math.abs(t)<.12?'Mixed':t>0?'Helpful conditions':'Difficult conditions',parts}})}
const safe=u=>/^https?:\/\//.test(u||'')?u:'';
// Every story with real macro weight is judged, pinned or not. How much it counts comes from its importance score.
export function events(reports,pins,now=Date.now()){const held=new Set(pins.map(p=>p.id));return reports.filter(r=>!held.has(r.id)&&!/^Early report/.test(r.remarks||'')&&(r.impact?.score||0)>=46&&now-r.releasedAt<2*day&&!/^(?:FAA|Airport|Disaster|Cyclones|Tanker)/.test(r.role||'')&&!/stocks$|products$/.test(r.role||'')).sort((a,b)=>b.impact.score-a.impact.score).slice(0,40).map(r=>({id:r.id,title:r.headline||r.title,url:r.url,at:r.at||now,out:r.releasedAt,s:clamp(r.impact.score/85,.5,1),x:shock(r),from:r.impact.level+' event'}))}
// Raise this when stories are read differently, so skips made under the old rules are judged again.
const reading=3;
// Hours the main markets were open since the news. A weekend adds none, a normal weekday adds up fast.
export function openHours(from,to){let n=0;for(let t=from+36e5;t<=to&&n<60;t+=36e5){const d=new Date(t-5*36e5),w=d.getUTCDay(),x=d.toISOString().slice(5,10);if(w>0&&w<6&&x!=='12-25'&&x!=='01-01')n++}return n}
// One pass: study markets, judge each new story once per new price, place pretend orders, then score everything.
export function run({paper,prices,state,reports,pins,why=null,search=null,now=Date.now()}){
 // What the lead concluded about the oil move decides how much oil stories count, and whether the move is likely to last.
 const oilMove=(why?.open||[]).find(p=>p.id==='prices:oil'),threat=oilMove?.causes.find(c=>/Middle East/.test(c.name))?.label,firm=oilMove&&/^(?:Stated|Likely)$/.test(oilMove.label)?oilMove.best.toLowerCase():'';
 const b=paper?.v===1?paper:{v:1,start:now,orders:[],log:[],news:[]},S=prices.series||{},ctx=context(state,reports,pins,S,now,why),views=Object.fromEntries(Object.keys(book).map(k=>[k,study(k,S,ctx)]).filter(([,v])=>v));
 {const once=new Set();b.log=b.log.filter(l=>!l.no||!once.has(l.id)&&once.add(l.id))}
 let sim=simulate(b.orders,S,b.start,now);
 const stories=[...pins.map(p=>({id:p.id,title:p.title,url:p.url,at:p.pinnedAt,out:p.releasedAt,s:clamp(.5+.1*(p.strength-2)+.05*p.links.filter(l=>!l.pattern).length,.6,1),x:shock({...p.source,releasedAt:p.releasedAt}),from:'Pinned story'})),...events(reports,pins,now)];
 for(const [code,k,sg] of [['WCESTUS1','WTI',-1],['WGTSTUS1','GASOLINE',-1],['WDISTUS1','DIESEL',-1]]){const x=ctx.stocks[code],rel=x&&Date.parse(x.release);if(x&&Math.abs(x.surprise??0)>=1.5&&now-(rel||Date.parse(x.day)+5*day)<3*day)stories.push({id:'EIA-'+code+'-'+x.day,title:x.name+' stocks '+(x.delta>0?'rose ':'fell ')+Math.abs(x.delta/1000).toFixed(1)+'M barrels, far from usual for the season',url:'https://www.eia.gov/petroleum/supply/weekly/',at:now,out:rel||undefined,s:1,x:{scene:'Unusual US stock change',why:x.delta<x.usual?'Less in storage than usual for the season points to tight supply.':'More in storage than usual for the season points to weak demand or ample supply.',m:{[k]:clamp(sg*x.surprise/2.5)}},from:'Official data'})}
 // Prices arrive one to several days late, so a story is kept until three closes that include it have been judged. Without this, weekend news was dropped before it could ever count as priced in.
 const live=new Set(stories.map(s=>s.id));b.watch=(b.watch||[]).filter(w=>now-(w.out??w.at)<9*day&&!live.has(w.id));stories.push(...b.watch);b.watch=stories.filter(s=>s.x&&Object.values(s.x.m).some(v=>Math.abs(v*s.s)>=.4)&&now-(s.out??s.at)<9*day).map(({id,title,url,at,out,s,x,from})=>({id,title,url,at,out,s,x,from})).slice(0,60);
 // A claim that someone in a position to know disputes counts for 60%. An order that has not filled yet is cancelled if that leaves the news too weak, before any new price is seen.
 for(const s of stories){const d=search?.done?.['ev:'+s.id]?.denial;if(d)s.disputed={title:String(d.title).slice(0,160),domain:d.domain}}
 const part=s=>s.disputed?.6:1,open=new Map(stories.map(s=>[s,openHours(s.out??s.at,now)]));
 for(const o of b.orders){const s=stories.find(s=>s.id===o.id&&s.disputed);if(!s||o.cancel||!sim.waiting.some(w=>w.id===o.id&&w.k===o.k)||Math.abs((s.x?.m[o.k]||0)*s.s*part(s))>=.4)continue;o.cancel={at:now,why:'The claim behind it is disputed: '+s.disputed.title};for(const l of b.log)if(l.id===o.id&&!l.no)l.no='Cancelled before it filled. The claim behind it is disputed.';sim=simulate(b.orders,S,b.start,now)}
 const closes=(k,s)=>days(S[k]).filter(d=>d>nyDate(s.out??s.at)).length;
 for(const s of stories){
  if(!s.x)continue;
  const oily=/Middle East|oil producers|Oil supply/.test(s.x.scene),tilt=!oily||!threat?1:/Stated|Likely/.test(threat)?1.15:threat==='Unlikely'?.8:1,cause=(s.disputed?'Another report disputes this, so it counts for 60%: “'+s.disputed.title+'” ('+s.disputed.domain+'). ':'')+(tilt===1?'':tilt>1?'The lead thinks threats like this are driving oil prices now, so it counts for more.':'The lead does not think threats like this are driving oil prices now, so it counts for less.');
  const main=Object.entries(s.x.m).sort((a,b)=>Math.abs(b[1])-Math.abs(a[1]))[0];
  // Every story with a guess is scored later against what prices really did, traded or not.
  if(main&&!b.news.some(n=>n.id===s.id||n.k===main[0]&&n.scene===s.x.scene&&now-n.at<2*day)&&Math.abs(main[1])>=.15)b.news.push({id:s.id,title:s.title,url:safe(s.url),at:now,k:main[0],dir:Math.sign(main[1]),scene:s.x.scene});
  if(b.orders.some(o=>o.id===s.id))continue;
  const opts=Object.entries(s.x.m).filter(([k])=>views[k]).map(([k,m])=>judge(k,clamp(m*s.s*tilt*part(s)*(closes(k,s)?1:1-.5*Math.min(1,open.get(s)/20))),views[k])).map(o=>o.priced?fade(o,views[o.k],S[o.k],{seen:closes(o.k,s)>0,lasting:oil.includes(o.k)?firm:''}):o),stamp=opts.map(o=>views[o.k].date).sort().at(-1)||'';for(const o of opts)if(!o.no&&!o.style&&closes(o.k,s)>1)o.no='The news is already in several days of prices, so it is too late to follow.';
  // Old news is not an opening. After most of a trading day, whoever was going to react has reacted.
  for(const o of opts)if(!o.no&&!o.style&&open.get(s)>=20)o.no='This news is old. Markets have been open for '+open.get(s)+' hours since, so they have likely reacted already.';
  if(!opts.length||b.log.some(l=>l.id===s.id&&l.stamp===stamp&&l.rv===reading))continue;
  opts.sort((a,b)=>!!a.no-!!b.no||Math.abs(b.total)-Math.abs(a.total));const pick=opts[0],v=views[pick.k];let no=pick.no,z={};
  if(!no&&now-Date.parse(v.date)>rules.fresh*(v.weekly?2.5:1)*day)no='Prices are too old to judge.';
  if(!no&&holds(sim,pick.k).length)no='There is already a trade in this market.';
  // Ten headlines about one event are one event.
  if(!no&&b.orders.some(o=>o.scene===s.x.scene&&now-o.at<5*day&&[...sim.open,...sim.waiting].some(p=>p.id===o.id&&p.k===o.k)))no='There is already a trade on this event.';
  if(!no&&sim.open.length+sim.waiting.length>=rules.maxOpen)no='The limit of '+rules.maxOpen+' open trades is reached.';
  if(!no){z=size(sim,pick.k,v.sigma,rules,pick.risk||rules.risk);if(z.size<200)no='Risk limits leave no room for another trade.'}
  const rec={id:s.id,at:now,stamp,rv:reading,title:s.title,url:safe(s.url),scene:s.x.scene,why:s.x.why,from:s.from,k:pick.k,dir:pick.dir,total:pick.total,parts:pick.parts,no,...(cause?{cause}:{}),...(pick.style?{style:pick.style,past:pick.past,weak:pick.weak}:{})};
  // A story judged again on newer prices replaces its earlier skip, so the list shows each story once.
  b.log=b.log.filter(l=>l.id!==s.id||!l.no);b.log.unshift(rec);
  if(!no){b.orders.push({id:s.id,at:now,k:pick.k,dir:pick.dir,size:z.size,stop:z.stop,...(!pick.style&&v.weekly?{hold:4}:{}),...(pick.style?{style:pick.style,target:pick.target,hold:pick.hold,past:pick.past,weak:pick.weak}:{}),title:s.title,url:safe(s.url),scene:s.x.scene,why:s.x.why,parts:pick.parts,seen:v.drivers.map(({name,move,corr,pull})=>({name,move,corr,pull})),facts:v.facts});sim=simulate(b.orders,S,b.start,now)}
 }
 // Leave early when newer news points clearly the other way for that market. A headline never rewrites itself, so waiting for the same story to change would wait forever.
 for(const o of b.orders)if(!o.quit&&o.style!=='fade'){const s=stories.find(s=>s.x&&s.id!==o.id&&(s.out??s.at)>o.at&&(s.x.m[o.k]||0)*s.s*o.dir<=-.35);if(s)o.quit={at:now,why:'Newer news pointed the other way',by:s.title.slice(0,140)}}
 b.log=b.log.slice(0,200);b.news=b.news.slice(-400);sim=simulate(b.orders,S,b.start,now);
 return {paper:b,market:{at:now,start:b.start,rules,equity:+sim.equity.toFixed(2),cash:rules.start,costs:+sim.costs.toFixed(2),curve:sim.curve.slice(-520),spx:S.SPX||{},open:sim.open,waiting:sim.waiting,closed:sim.closed.slice(-200),log:b.log.slice(0,40),views:Object.values(views).map(({sigma,z3,...v})=>v),companies:companies(ctx),crack:ctx.crackNow,metrics:score(sim,S,rules),news:newsCheck(b.news,S)}};
}
// Did prices go the way the story suggested 1, 5 and 20 trading days later?
export function newsCheck(news,S){
 const rows=news.map(n=>{const ds=days(S[n.k]).filter(d=>d>nyDate(n.at)),base=S[n.k]?.[ds[0]],r=j=>ds[j]?+(100*n.dir*(S[n.k][ds[j]]/base-1)).toFixed(2):null;return {...n,name:label(n.k),after:{1:r(1),5:r(5),20:r(20)}}});
 return {rows:rows.slice(-40).reverse(),by:[1,5,20].map(j=>{const v=rows.map(r=>r.after[j]).filter(x=>x!=null);return {days:j,n:v.length,right:v.filter(x=>x>0).length,avg:v.length?+mean(v).toFixed(2):null}})};
}
if(process.argv[1]===new URL(import.meta.url).pathname){
 const dir=process.argv[2]||'data',load=(f,d)=>{try{return JSON.parse(fs.readFileSync(dir+'/'+f,'utf8'))}catch{return d}},save=(f,v)=>fs.writeFileSync(dir+'/'+f,JSON.stringify(v));
 const {paper,market}=run({paper:load('paper.json',null),prices:load('prices.json',{}),state:load('state.json',{}),reports:load('reports.json',[]),pins:load('pins.json',[]),why:load('why.json',null),search:load('search.json',null)});
 save('paper.json',paper);save('market.json',market);
 console.log('Paper account $'+market.equity+', '+market.open.length+' open, '+market.waiting.length+' waiting, '+market.closed.length+' closed. '+market.views.length+' markets studied.');
 for(const l of market.log.slice(0,8))console.log((l.no?'Skipped ':'TRADED ')+l.k+' '+(l.dir>0?'up':'down')+' '+l.total+' | '+l.title.slice(0,80)+' | '+(l.no||'order placed'));
}
