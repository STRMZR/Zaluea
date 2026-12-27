// Free official prices: EIA spot energy, US Treasury yields and ECB exchange rates. No keys. AGPL-3.0-only.
const day=864e5,num=s=>{const n=+String(s).replace(/[,$]/g,'');return Number.isFinite(n)?n:NaN},text=h=>h.replace(/<[^>]*>/g,' ').replace(/&nbsp;|&#160;/g,' ').replace(/&amp;/g,'&').replace(/\s+/g,' ').trim(),iso=(y,m,d)=>y+'-'+String(m).padStart(2,'0')+'-'+String(d).padStart(2,'0'),months='jan feb mar apr may jun jul aug sep oct nov dec'.split(' ');
export const energy={WTI:'RWTC',BRENT:'RBRTE',GASOLINE:'EER_EPMRU_PF4_RGC_DPG',DIESEL:'EER_EPD2DXL0_PF4_RGC_DPG',HEATING:'EER_EPD2F_PF4_Y35NY_DPG',JET:'EER_EPJK_PF4_RGC_DPG',PROPANE:'EER_EPLLPA_PF4_Y44MB_DPG',NATGAS:'RNGWHHD'};
export const url=k=>k==='NATGAS'?'https://www.eia.gov/dnav/ng/hist/rngwhhdD.htm':'https://www.eia.gov/dnav/pet/hist/LeafHandler.ashx?n=PET&s='+energy[k]+'&f=D';
export const links={eia:'https://www.eia.gov/todayinenergy/prices.php',fx:'https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist-90d.xml',fxAll:'https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.xml',goods:'https://www.bankofcanada.ca/valet/observations/group/BCPI_WEEKLY/json?recent=260',rates:y=>'https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/'+y+'/all?type=daily_treasury_yield_curve&field_tdr_date_value='+y+'&_format=csv'};
// EIA history: one row per week, "2026 Dec-21 to Dec-25" then Monday to Friday.
export function history(html,keep=520){
 const out={};
 for(const [,r] of html.matchAll(/<tr\b[^>]*>([\s\S]*?)<\/tr>/gi)){
  const c=[...r.matchAll(/<td\b[^>]*>([\s\S]*?)<\/td>/gi)].map(m=>text(m[1])),m=c[0]?.match(/^(\d{4}) ([A-Z][a-z]{2})- ?(\d{1,2}) to/);if(!m)continue;
  const start=Date.UTC(+m[1],months.indexOf(m[2].toLowerCase()),+m[3]);
  for(let i=0;i<5;i++){const v=c[i+1]?num(c[i+1]):NaN;if(c[i+1]&&Number.isFinite(v))out[new Date(start+i*day).toISOString().slice(0,10)]=v}
 }
 const days=Object.keys(out).sort();if(days.length<30)throw Error('No price history found');return Object.fromEntries(days.slice(-keep).map(d=>[d,out[d]]));
}
// EIA daily page: the same series one business day later, plus the S&P 500 close.
// The table names also appear in footnotes, so only a heading with a date right after it counts.
const heading=(html,re)=>{for(const m of html.matchAll(re))if(/^[^\d]{0,90}\d{1,2}\/\d{1,2}\/\d{2,4}/.test(text(html.slice(m.index,m.index+900))))return m.index;return -1};
export function daily(html){
 const out={},date=(from,label)=>{const m=html.slice(from,from+1500).replace(/<[^>]*>/g,' ').match(/(\d{1,2})\/(\d{1,2})\/(\d{2,4})/);if(!m)throw Error('No date for '+label);return iso(m[3].length===2?'20'+m[3]:m[3],m[1],m[2])};
 const at=heading(html,/Wholesale Spot Petroleum/gi);if(at<0){const i=html.search(/Wholesale Spot Petroleum/i);throw Object.assign(Error('EIA daily prices changed layout'),{sample:html.slice(Math.max(0,i-200),i+4000)})}const d=date(at,'energy');let product='';
 const rest=['Retail Petroleum','Financial Indicators','Energy Futures'].map(n=>html.indexOf(n,at+30)).filter(i=>i>0),end=rest.length?Math.min(...rest)-at:-1,part=html.slice(at,end>0?at+end:undefined);
 for(const [,r] of part.matchAll(/<tr\b[^>]*>([\s\S]*?)<\/tr>/gi)){
  const c=[...r.matchAll(/<t[dh]\b[^>]*>([\s\S]*?)<\/t[dh]>/gi)].map(m=>text(m[1])).filter(Boolean),i=c.findIndex(x=>/^\$?\d+\.\d+$/.test(x));if(i<1)continue;
  if(i>1)product=c[i-2];const area=c[i-1],k=/crude/i.test(product)?/^WTI/i.test(area)?'WTI':/^Brent/i.test(area)?'BRENT':'':/heating/i.test(product)&&/NY|New York/i.test(area)?'HEATING':/diesel/i.test(product)&&/Gulf/i.test(area)?'DIESEL':/propane/i.test(product)&&/Belvieu/i.test(area)?'PROPANE':'';
  if(k)out[k]={d,v:num(c[i])};
 }
 if(!out.WTI&&!out.BRENT)throw Object.assign(Error('EIA daily prices unreadable'),{sample:part.slice(0,5000)});
 const f=heading(html,/Financial Indicators/gi),row=f>=0&&[...html.slice(f,f+9000).matchAll(/<tr\b[^>]*>([\s\S]*?)<\/tr>/gi)].map(m=>text(m[1])).find(x=>/S&P 500/i.test(x)),v=row&&num(row.replace(/S&P 500/i,'').match(/[\d,]+\.\d+/)?.[0]);
 if(v>500)try{out.SPX={d:date(f,'stocks'),v}}catch{}
 return out;
}
export function yields(csv){
 const [h,...rows]=csv.trim().split(/\r?\n/),f=h.replace(/"/g,'').split(','),i=f.indexOf('10 Yr'),j=f.indexOf('2 Yr');if(i<0||j<0)throw Error('Treasury table changed');
 const ten={},two={};for(const r of rows){const c=r.replace(/"/g,'').split(','),m=c[0].match(/^(\d\d)\/(\d\d)\/(\d{4})$/);if(m&&+c[i]&&+c[j]){const d=iso(m[3],+m[1],+m[2]);ten[d]=+c[i];two[d]=+c[j]}}
 if(!Object.keys(ten).length)throw Error('No Treasury yields');return {ten,two};
}
export function rates(xml){
 const out={};for(const [,d,b] of xml.matchAll(/<Cube time=["'](\d{4}-\d\d-\d\d)["']>([\s\S]*?)<\/Cube>\s*(?=<Cube time|<\/Cube>)/g)){const r=Object.fromEntries([...b.matchAll(/currency=["'](\w{3})["'] rate=["']([\d.]+)["']/g)].map(m=>[m[1],+m[2]]));if(r.USD&&r.JPY&&r.GBP&&r.CAD&&r.SEK&&r.CHF)out[d]=r}
 if(!Object.keys(out).length)throw Error('No exchange rates');return out;
}
// The six-currency dollar basket with its usual fixed weights, worked out from ECB rates.
export const dollar=r=>50.14348112*r.USD**-.576*(r.JPY/r.USD)**.136*(r.GBP/r.USD)**.119*(r.CAD/r.USD)**.091*(r.SEK/r.USD)**.042*(r.CHF/r.USD)**.036;
// A 10-year Treasury index: each day earns its yield and is repriced as a par bond at the new one.
export function bondIndex(ten){
 const ds=Object.keys(ten).sort(),out={};let v=100;
 ds.forEach((d,i)=>{if(i){const y0=ten[ds[i-1]]/100,y=ten[d]/100,gap=(Date.parse(d)-Date.parse(ds[i-1]))/day/365,n=20,q=1+y/2;let p=0;for(let k=1;k<=n;k++)p+=y0/2/q**k;p+=1/q**n;v*=p+y0*gap}out[d]=+v.toFixed(4)});return out;
}
// Currencies priced in dollars, so a rise always means the currency got stronger. The number is how many units one quote covers.
export const money={EUR:1,GBP:1,JPY:100,CNY:1,KRW:1000,INR:100,IDR:10000,AUD:1,CAD:1,BRL:1,MXN:1,ZAR:1,TRY:1,ILS:1};
export const worth=(r,c)=>c==='EUR'?r.USD:r[c]?r.USD/r[c]*money[c]:null;
// Bank of Canada weekly commodity indexes in US dollars. No key needed.
export const goods={METALS:'W.MTLS',FOOD:'W.AGRI',WOOD:'W.FOPR'};
export function indexes(json){const out={METALS:{},FOOD:{},WOOD:{}};for(const o of JSON.parse(json).observations||[])for(const [k,id] of Object.entries(goods)){const v=+o[id]?.v;if(v>0&&/^\d{4}-\d\d-\d\d$/.test(o.d))out[k][o.d]=v}if(Object.keys(out.METALS).length<3)throw Error('Commodity index table changed');return out}
const weekday=t=>![0,6].includes(new Date(t).getUTCDay());
// The newest day a source should already have, given the hour (UTC) it publishes and how many business days it lags.
export function expected(now,hour,lag=0){let t=now-hour*36e5;while(!weekday(t))t-=day;for(let i=0;i<lag;i++){do t-=day;while(!weekday(t))}return new Date(t).toISOString().slice(0,10)}
// Asks a source only when it should have something newer, and backs off when it does not (holidays, late posts).
export function due(m,last,want,now,retry=60){if(!m?.tried)return true;if(last>=want)return false;const gap=Math.min(12*60,retry*2**Math.min(4,m.empty||0));return now-m.tried>=gap*60000-30000}
export async function refresh(p,get,now=Date.now(),wait=ms=>new Promise(r=>setTimeout(r,ms))){
 const s=p.series??={},m=p.meta??={},log=[],newest=k=>Object.keys(s[k]||{}).sort().at(-1)||'';
 const put=(k,o)=>{s[k]={...(s[k]||{}),...o};const ds=Object.keys(s[k]).sort();for(const d of ds.slice(0,-520))if(!p.keep||d<p.keep)delete s[k][d]};
 async function ask(name,want,keys,retry,fn){
  const x=m[name]??={};if(x.v!==3){x.v=3;delete x.sample;x.tried=0;delete x.tags}const before=keys.map(newest).join();if(!due(x,keys.map(newest).sort()[0],want,now,retry))return;x.tried=now;
  try{await fn(x);x.error=null}catch(e){x.error=String(e.cause?.code||e.message).slice(0,120);if(e.sample)x.sample=e.sample}
  x.empty=keys.map(newest).join()===before?(x.empty||0)+1:0;log.push(name+(x.error?' failed: '+x.error:x.empty?' nothing new':' updated'));await wait(400);
 }
 // History pages are refreshed by EIA about weekly, so they are asked for at most once a day.
 for(const k of Object.keys(energy)){const x=m['h'+k]??={};if(x.tried&&now-x.tried<(x.error?6*36e5:23.5*36e5))continue;x.tried=now;try{const h=await get(url(k),x);if(h!=null)put(k,history(h));x.error=null;log.push(k+(h==null?' unchanged':' history'))}catch(e){x.error=String(e.cause?.code||e.message).slice(0,120);log.push(k+' failed: '+x.error)}await wait(700)}
 await ask('eia',expected(now,13,1),['WTI','BRENT'],30,async x=>{const h=await get(links.eia,x);if(h==null)return;for(const [k,{d,v}] of Object.entries(daily(h))){const l=s[k]?.[newest(k)];if(!l||Math.abs(v/l-1)<.4)put(k,{[d]:v})}});
 await ask('rates',expected(now,21),['Y10'],90,async x=>{const y=new Date(now).getUTCFullYear();if(!s.Y10)try{const o=yields(await get(links.rates(y-1),{}));put('Y10',o.ten);put('Y2',o.two)}catch{}const h=await get(links.rates(y),x);if(h!=null){const o=yields(h);put('Y10',o.ten);put('Y2',o.two)}});
 const quotes=h=>{const all=Object.entries(rates(h)).sort().slice(-520);put('USD',Object.fromEntries(all.map(([d,r])=>[d,+dollar(r).toFixed(4)])));for(const c of Object.keys(money)){const o=Object.fromEntries(all.map(([d,r])=>[d,worth(r,c)]).filter(([,v])=>v>0).map(([d,v])=>[d,+v.toPrecision(6)]));if(Object.keys(o).length)put(c,o)}};
 // Two years of rates are fetched once, so currencies can be judged from day one. After that the short file is enough.
 const long=m.fxAll??={};if(Object.keys(s.EUR||{}).length<400&&!(now-long.tried<12*36e5)){long.tried=now;try{quotes(await get(links.fxAll,{}));log.push('two years of exchange rates');long.error=null}catch(e){long.error=String(e.message).slice(0,120);log.push('exchange rate history failed: '+long.error)}}
 await ask('fx',expected(now,15.25),['USD','EUR'],60,async x=>{const h=await get(links.fx,x);if(h!=null)quotes(h)});
 // Weekly indexes: asked for once the last one is over a week old, then twice a day at most.
 await ask('goods',new Date(now-8*day).toISOString().slice(0,10),['METALS'],180,async x=>{const h=await get(links.goods,x);if(h!=null)for(const [k,o] of Object.entries(indexes(h)))put(k,o)});
 if(s.Y10)s.TREASURY=bondIndex(s.Y10);
 return log;
}
