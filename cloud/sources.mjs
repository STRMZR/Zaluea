// Official and regional macro sources. Each has its own filter, so only material that could move an economy or a market gets in. AGPL-3.0-only.
import {rss} from '../meridian/feeds.mjs';
import {relevant} from './macro.mjs';
const min=60000,day=864e5,clean=s=>String(s||'').replace(/<!\[CDATA\[|\]\]>/g,'').replace(/<[^>]*>/g,' ').replace(/&amp;/g,'&').replace(/&#0?39;|&rsquo;/g,'’').replace(/&quot;/g,'"').replace(/\s+/g,' ').trim(),http=s=>/^https?:\/\//.test(s||'')?s:'';
const feed=(keep,drop)=>xml=>rss(xml).filter(x=>keep.test(x.title)&&!drop?.test(x.title));
// Regional agencies publish everything, so their stories must pass the same subject and noise filter as world coverage.
const regional=xml=>rss(xml).filter(x=>relevant(x.title));
// RSS 1.0, used by the Bank for International Settlements.
export function rdf(xml){return [...xml.matchAll(/<item\b[^>]*>([\s\S]*?)<\/item>/gi)].map(([,s])=>{const g=k=>clean(s.match(new RegExp('<'+k+'(?: [^>]*)?>([\\s\\S]*?)</'+k+'>','i'))?.[1]);return {title:g('title').slice(0,240),url:http(g('link')),at:Date.parse(g('dc:date'))}}).filter(x=>x.title&&Number.isFinite(x.at)).sort((a,b)=>b.at-a.at)}
// Shanghai Metals Market writes "17:57:55 Nov 07, 2026" in Beijing time.
export function smm(xml){return [...xml.matchAll(/<item\b[^>]*>([\s\S]*?)<\/item>/gi)].map(([,s])=>{const g=k=>clean(s.match(new RegExp('<'+k+'(?: [^>]*)?>([\\s\\S]*?)</'+k+'>','i'))?.[1]),raw=g('pubDate'),m=raw.match(/^(\d\d:\d\d:\d\d) ([A-Z][a-z]{2} \d\d, \d{4})$/);return {title:g('title').replace(/\s*\[SMM[^\]]*\]\s*/g,' ').trim().slice(0,240),url:http(g('link')),at:m?Date.parse(m[2]+' '+m[1]+' GMT+0800'):Date.parse(raw)}}).filter(x=>x.title&&Number.isFinite(x.at)&&relevant(x.title)&&!/\b(?:exhibition|conference|premiums? (?:quoted|today)|operating rate|SMM (?:analysis|review|morning)|spot (?:trades|transactions)|inquir\w+)\b/i.test(x.title)).sort((a,b)=>b.at-a.at)}
// Sanctions and export controls, as published in the Federal Register.
export function rules(json){
 const seen=new Set();return JSON.parse(json).results.map(r=>{const bis=/Industry and Security/.test(JSON.stringify(r.agencies||r.agency_names||'')),who=bis?'US export controls':'US sanctions',about=clean(r.abstract),names=about.match(/\b(?:Iran|Russia|China|Venezuela|Cuba|North Korea|Syria|Belarus|Yemen|Houthis?|Iraq|Lebanon|Sudan|Myanmar|Burma|Afghanistan)\w*\b/g);
  const generic=/^Notice of OFAC Sanctions Actions?$/i.test(r.title);return {title:generic?'US adds or changes sanctions'+(names?' related to '+[...new Set(names)].slice(0,3).join(', '):''):who+': '+clean(r.title),url:http(r.html_url),at:Date.parse(r.publication_date),summary:about.slice(0,300)}}).filter(x=>Number.isFinite(x.at)&&!/information collection|agency information|advisory committee|meeting|order denying|denial of export privileges|paperwork/i.test(x.title)).filter(x=>{const k=x.title+x.at;return !seen.has(k)&&seen.add(k)});
}
// Monthly sales of Taiwan's largest chip and electronics makers, from the exchange's open data. A month is reported once.
const watch={2330:'TSMC',2317:'Foxconn (Hon Hai)',2454:'MediaTek'};
export function taiwan(json,s,now=Date.now()){
 const first=s.first??={},out=[];for(const r of JSON.parse(json)){const n=watch[r['公司代號']],ym=String(r['資料年月']||'');if(!n||!/^\d{5}$/.test(ym))continue;const y=+ym.slice(0,3)+1911,m=+ym.slice(3),k=n+ym,sales=+r['營業收入-當月營收'],yoy=+r['營業收入-去年同月增減(%)'],mom=+r['營業收入-上月比較增減(%)'];if(!(sales>0)||!Number.isFinite(yoy))continue;
  // Sales are due by the 10th of the next month, so anything first seen long after that is old news.
  const due=Date.UTC(y,m,10);first[k]??=now-due>5*day?due:now;const month=new Date(Date.UTC(y,m-1,1)).toLocaleDateString('en-US',{month:'long',timeZone:'UTC'}),way=v=>(v>=0?'up ':'down ')+Math.abs(v).toFixed(0)+'%';
  out.push({title:n+' '+month+' sales '+way(yoy)+' from a year earlier',url:'https://mops.twse.com.tw/',at:first[k],summary:'NT$'+(sales/1e6).toFixed(0)+' billion, '+way(mom)+' from the month before. Official filing with the Taiwan Stock Exchange.'})}
 if(!out.length)throw Error('Taiwan sales table changed');return out;
}
// Numbered notices to ships from the Panama Canal. The page gives no dates, so a notice counts from when it is first seen.
export function canal(html,s,now=Date.now()){
 const base=!s.first,first=s.first??={},out=[];for(const [,u,t] of html.matchAll(/<a\b[^>]*href="([^"]+\.pdf)"[^>]*>([\s\S]*?)<\/a>/gi)){const m=u.match(/uploads\/(20\d\d)\/(\d\d)\/[^"]*?adv[^\d]*(\d+)[-_]?(20)?\d\d[-_](.+)\.pdf$/i);if(!m)continue;const label=clean(t),title=(label.length>15&&!/^(?:download|view|pdf)/i.test(label)?label:decodeURIComponent(m[5]).replace(/[-_]+/g,' ')).replace(/^A-?\d+-\d+\s*:?\s*/,'').trim();
  const k=m[1]+'-'+m[3];if(out.some(x=>x.k===k))continue;first[k]??=base?Date.UTC(+m[1],m[2]-1,1):now;if(/draft|slots?|booking|transit (?:capacity|restriction)|water|lane|outage|maintenance|closure|suspen/i.test(title)&&!/monthly|summary|netzero|clarification/i.test(title))out.push({k,title:'Panama Canal: '+title.charAt(0).toUpperCase()+title.slice(1),url:http(u),at:first[k]})}
 if(!Object.keys(first).length)throw Error('No canal notices found');return out.map(({k,...x})=>x).slice(0,12);
}
const bank='Published by the ';
export const sources={
 ecb:{every:15,url:'https://www.ecb.europa.eu/rss/press.html',role:'Central bank',from:bank+'European Central Bank.',home:'Germany',size:3,read:feed(/monetary policy (?:decisions?|statement)|interest rate|emergency|liquidity|swap line|wage tracker|asset purchase|inflation|financial stability review/i,/survey of|appoint|banknote/i)},
 boe:{every:15,url:'https://www.bankofengland.co.uk/rss/news',role:'Central bank',from:bank+'Bank of England.',home:'UK',size:2,read:feed(/bank rate|monetary policy (?:summary|report)|\bgilts?\b|emergency|liquidity|financial stability report|stress test|market intervention/i,/minutes of the (?:money market|court)|transcript|appoint/i)},
 boj:{every:15,url:'https://www.boj.or.jp/en/rss/whatsnew.xml',role:'Central bank',from:bank+'Bank of Japan.',home:'Japan',size:3,read:feed(/statement on monetary policy|minutes of the monetary policy meeting|outlook for economic|tankan|change in the guideline|outright purchases of japanese|emergency|intervention/i,/results? of|competitive auction/i)},
 speeches:{every:60,url:'https://www.bis.org/doclist/cbspeeches.rss',role:'Official statements',from:'A central banker\'s speech, listed by the Bank for International Settlements.',home:'Switzerland',size:0,read:x=>rdf(x).filter(r=>/monetary policy|inflation|interest rates?|financial stability|exchange rate|recession/i.test(r.title)).slice(0,6)},
 wto:{every:60,url:'https://www.wto.org/library/rss/latest_news_e.xml',role:'Official statements',from:bank+'World Trade Organization.',home:'Switzerland',size:0,read:feed(/dispute|panel|appellate|tariff|safeguard|trade (?:statistics|forecast|barometer|growth|volume)|restrict|agreement enters|accession/i,/workshop|seminar|technical assistance|young/i)},
 sanctions:{every:60,url:'https://www.federalregister.gov/api/v1/documents.json?conditions%5Bagencies%5D%5B%5D=foreign-assets-control-office&conditions%5Bagencies%5D%5B%5D=industry-and-security-bureau&order=newest&per_page=20',role:'Sanctions and export controls',from:'Published in the US Federal Register.',home:'United States',size:3,read:rules},
 canal:{every:180,url:'https://pancanal.com/en/maritime-services/advisory-to-shipping/',role:'Canal notices',from:bank+'Panama Canal Authority.',home:'Panama Canal',size:2,read:canal},
 taiwan:{every:720,url:'https://openapi.twse.com.tw/v1/opendata/t187ap05_L',role:'Company data',from:'Official filing with the Taiwan Stock Exchange.',home:'Taiwan',size:3,read:taiwan},
 smm:{every:30,url:'https://rss.metal.com/news/industry_news.xml',role:'Regional press',from:'Published by Shanghai Metals Market, a Chinese metals price service.',home:'China',size:2,read:smm},
 antara:{every:30,url:'https://en.antaranews.com/rss/business-investment.xml',role:'Regional press',from:'Published by ANTARA, Indonesia\'s state news agency.',home:'Indonesia',size:1,read:regional},
 brasil:{every:60,url:'https://agenciabrasil.ebc.com.br/en/rss/economia/feed.xml',role:'Regional press',from:'Published by Agência Brasil, Brazil\'s public news agency.',home:'Brazil',size:1,read:regional},
 astana:{every:60,url:'https://astanatimes.com/feed/',role:'Regional press',from:'Published by The Astana Times in Kazakhstan.',home:'Kazakhstan',size:1,read:regional},
 africa:{every:60,url:'https://allafrica.com/tools/headlines/rdf/business/headlines.rdf',role:'Regional press',from:'Listed by AllAfrica, which gathers African news outlets.',home:'',size:0,read:regional}
};
export const publisherName=k=>({ecb:'European Central Bank',boe:'Bank of England',boj:'Bank of Japan',speeches:'BIS',wto:'WTO',sanctions:'US Federal Register',canal:'Panama Canal Authority',taiwan:'Taiwan Stock Exchange',smm:'Shanghai Metals Market',antara:'ANTARA',brasil:'Agência Brasil',astana:'Astana Times',africa:'AllAfrica'}[k]);
// Known dates, copied from each publisher's own 2027 schedule on 2026-12-26. Times are local to the publisher.
const zoned=(d,t,tz)=>{const guess=Date.parse(d+'T'+t+':00Z'),p=Object.fromEntries(new Intl.DateTimeFormat('en-US',{timeZone:tz,hourCycle:'h23',year:'numeric',month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit'}).formatToParts(guess).map(x=>[x.type,x.value]));return guess-(Date.UTC(p.year,p.month-1,p.day,p.hour,p.minute)-guess)};
const NY='America/New_York',list=[
 ['US jobs report','01-08 02-05 03-05 04-02 05-07 06-04 07-02 08-06 09-03 10-08 11-05 12-03','08:30',NY,'economy',85,'The most watched sign of how the US economy is doing. It moves the dollar and bonds within minutes.','https://www.bls.gov/schedule/2027/home.htm',['USD','TREASURY']],
 ['US consumer prices (CPI)','01-13 02-11 03-10 04-13 05-12 06-10 07-14 08-11 09-14 10-14 11-10 12-10','08:30',NY,'economy',85,'US inflation decides how fast the Federal Reserve moves rates.','https://www.bls.gov/schedule/2027/home.htm',['USD','TREASURY']],
 ['US producer prices (PPI)','01-14 02-12 03-12 04-14 05-13 06-11 07-15 08-10 09-10 10-15 11-12 12-15','08:30',NY,'economy',55,'Costs for US businesses, an early hint of consumer prices.','https://www.bls.gov/schedule/2027/home.htm',['USD','TREASURY']],
 ['Federal Reserve rate decision','01-27 03-17 04-28 06-09 07-28 09-15 10-27 11-17','14:00',NY,'economy',95,'Sets the price of dollars for the whole world.','https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm',['USD','TREASURY']],
 ['European Central Bank rate decision','02-04 03-18 04-29 06-10 07-22 09-09 10-28 12-16','14:15','Europe/Berlin','economy',88,'Sets rates for the euro area.','https://www.ecb.europa.eu/press/calendars/mgcgc/html/index.en.html',['EUR']],
 ['Bank of Japan rate decision','01-22 03-18 04-28 06-11 07-22 09-22 10-29 12-17','12:00','Asia/Tokyo','economy',84,'Japan is a cheap place to borrow, so a change can move money worldwide. The time varies.','https://www.boj.or.jp/en/mopo/mpmsche_minu/index.htm',['JPY']],
 ['Bank of England rate decision','02-04 03-18 04-29 06-17 07-29 09-16 11-04 12-16','12:00','Europe/London','economy',72,'Sets rates for the UK.','https://www.bankofengland.co.uk/monetary-policy/upcoming-mpc-dates',['GBP']],
 ['US crop and food supply report (WASDE)','01-12 02-10 03-10 04-09 05-12 06-11 07-09 08-12 09-10 10-08 11-10 12-10','12:00',NY,'food',66,'The official view of world wheat, corn, rice and soybean supply.','https://www.usda.gov/about-usda/general-information/staff-offices/office-chief-economist/commodity-markets/wasde-report',['FOOD']]];
export const fixed=list.flatMap(([title,ds,t,tz,track,score,why,url,moves])=>ds.split(' ').map(d=>({title,at:zoned('2027-'+d,t,tz),track,score,why,url,moves})));
// US Bureau of Economic Analysis publishes its own dates as a file.
export const bea={every:1440,url:'https://apps.bea.gov/API/signup/release_dates.json',read(json){const o=JSON.parse(json),pick={'Gross Domestic Product':['US GDP',80,'How fast the US economy is growing.'],'Personal Income and Outlays':['US spending and PCE inflation',74,'Includes the inflation measure the Federal Reserve targets.'],'U.S. International Trade in Goods and Services':['US trade balance',56,'What the US buys from and sells to the world.']},out=[];for(const [k,[title,score,why]] of Object.entries(pick))for(const d of o[k]?.release_dates||[]){const at=Date.parse(d);if(Number.isFinite(at))out.push({title,at,track:'economy',score,why,url:'https://www.bea.gov/news/schedule',moves:['USD','TREASURY']})}if(!out.length)throw Error('Release dates changed');return out}};
// Everything scheduled in the next five weeks, soonest first. The weekly US oil report is on Wednesdays, a day later after most Monday holidays.
export function upcoming(extra=[],now=Date.now()){
 const oil=[];for(let t=now-day;t<now+36*day;t+=day){const d=new Date(t).toISOString().slice(0,10);if(new Date(d+'T12:00Z').getUTCDay()===3)oil.push({title:'US weekly oil stocks',at:zoned(d,'10:30',NY),track:'petroleum',score:58,why:'A surprise here moves crude and fuel prices the same day. Holidays can push it back a day.',url:'https://www.eia.gov/petroleum/supply/weekly/',moves:['WTI','GASOLINE','DIESEL']})}
 return [...fixed,...extra,...oil].filter(e=>e.at>now-2*36e5&&e.at<now+36*day).sort((a,b)=>a.at-b.at||b.score-a.score).slice(0,40);
}
