// Meridian, 2026-12-26. AGPL-3.0-only.
import { CHOKEPOINT_REGISTRY } from '../src/config/chokepoint-registry.ts';
export const areas = {
 Miami:[25.8,-80.29], Houston:[29.76,-95.37], London:[51.47,-0.46], Helsinki:[60.32,24.96],
 Singapore:[1.36,103.99], Dubai:[25.25,55.36], LosAngeles:[33.94,-118.41], Shanghai:[31.14,121.8],
 Tokyo:[35.55,139.78], Sydney:[-33.94,151.18], Panama:[9.07,-79.38], Amsterdam:[52.31,4.77]
};
export const series = {WCESTUS1:'Commercial crude',WCSSTUS1:'Strategic reserve',W_EPC0_SAX_YCUOK_MBBL:'Cushing crude',WGTSTUS1:'Gasoline',WDISTUS1:'Distillate'};
export const imf='https://hub.arcgis.com/api/download/v1/items/3da2b9ca97684916b75c4013f95d18ab/csv?redirect=true&layers=0';
const ais='https://meri.digitraffic.fi/api/ais/v1/';
export const faa='https://www.fly.faa.gov';
export const listURL = day => faa+'/adv/adv_list?whichAdvisories=ATCSCC&advisoryCategory=All&date='+day+'&airflow=true&ctop=true&gStop=true&gDelay=true&route=true&other=true';
export const feeds = {
 ships:ais+'locations', metadata:ais+'vessels', transits:imf,
 nas:'https://nasstatus.faa.gov/api/airport-status-information',
 hazards:'https://www.gdacs.org/xml/rss.xml', storms:'https://www.nhc.noaa.gov/index-at.xml',
 policy:'https://www.whitehouse.gov/briefings-statements/feed/', transport:'https://www.transportation.gov/rss.xml',
 register:'https://www.federalregister.gov/api/v1/documents.json?conditions%5Bagencies%5D%5B%5D=federal-aviation-administration&order=newest&per_page=10',
 world:'https://feeds.bbci.co.uk/news/world/rss.xml', shipping:'https://www.maritime-executive.com/articles.rss',
 fed:'https://www.federalreserve.gov/feeds/press_monetary.xml', fedrules:'https://www.federalreserve.gov/feeds/press_bcreg.xml'
};
export const airURL=area=>'https://api.adsb.lol/v2/point/'+areas[area].join('/')+'/65';
export const oilURL=code=>'https://www.eia.gov/dnav/pet/hist/LeafHandler.ashx?n=PET&s='+code+'&f=W';
export const dateKey=ms=>new Date(ms).toISOString().slice(0,10);
const clean=s=>String(s??'').replace(/<!\[CDATA\[([\s\S]*?)\]\]>/g,'$1').replace(/<[^>]*>/g,' ').replace(/&nbsp;/g,' ').replace(/&amp;/g,'&').replace(/&#(\d{1,6});/g,(_,n)=>String.fromCodePoint(+n)).replace(/&quot;/g,'"').replace(/\s+/g,' ').trim();
const tag=(s,k)=>clean(s.match(new RegExp('<'+k+'(?: [^>]*)?>([\\s\\S]*?)</'+k+'>','i'))?.[1]);
const http=s=>/^https?:\/\//i.test(s)?s:'';
const valid=(lat,lon)=>Number.isFinite(lat)&&Number.isFinite(lon)&&Math.abs(lat)<=90&&Math.abs(lon)<=180;
const required=xs=>{if(!xs.length)throw Error('No usable observations');return xs};
export function oil(s,code){
 if(!/Thousand Barrels/i.test(tag(s,'title'))||!s.toUpperCase().includes(code))throw Error('Unexpected EIA series or units');
 const rows=[];
 for(const r of s.matchAll(/<tr>([\s\S]*?)<\/tr>/gi)){
  const a=[...r[1].matchAll(/<td\b[^>]*>([\s\S]*?)<\/td>/gi)].map(x=>clean(x[1]));
  if(!/^\d{4}-[A-Za-z]{3}$/.test(a[0]))continue;
  for(let i=1;i<a.length-1;i+=2)if(/^\d\d\/\d\d$/.test(a[i])&&/^[\d,]+$/.test(a[i+1]))rows.push({day:a[0].slice(0,4)+'-'+a[i].replace('/','-'),kb:+a[i+1].replaceAll(',','')});
 }
 const last=required(rows).at(-1),prev=rows.at(-2);
 if(!prev||Date.parse(last.day)-Date.parse(prev.day)!==604800000)throw Error('Weekly pair unavailable');
 // How unusual this week's change is next to the same season in the last five years.
 const change=rows.slice(1).map((r,i)=>({t:Date.parse(r.day),d:r.kb-rows[i].kb})),now=change.at(-1),like=change.slice(0,-1).filter(c=>now.t-c.t<5.2*365.25*864e5&&Math.abs(((now.t-c.t)/864e5+182.6)%365.25-182.6)<=17).map(c=>c.d),mean=like.reduce((a,b)=>a+b,0)/like.length,sd=Math.sqrt(like.reduce((a,b)=>a+(b-mean)**2,0)/(like.length-1));
 return {name:series[code],...last,delta:last.kb-prev.kb,...(like.length>=12&&sd>0?{usual:Math.round(mean),surprise:+((now.d-mean)/sd).toFixed(2)}:{}),history:rows.slice(-52),release:s.match(/Release Date:\s*([\d/]+)/i)?.[1]};
}
export function transits(csv){
 const [h,...lines]=csv.trim().split(/\r?\n/),fields=h.split(','),idx=k=>fields.indexOf(k);
 if(['date','portname','n_total','n_tanker'].some(k=>idx(k)<0))throw Error('PortWatch schema changed');
 const ports=new Map(CHOKEPOINT_REGISTRY.map(c=>[c.portwatchName,{name:c.displayName,lat:c.lat,lon:c.lon,days:[]}]));
 for(const line of lines){
  const a=line.split(','),p=ports.get(a[idx('portname')]),day=a[idx('date')].replaceAll('/','-');
  if(p&&/^\d{4}-\d\d-\d\d$/.test(day)&&/^\d+$/.test(a[idx('n_tanker')])&&/^\d+$/.test(a[idx('n_total')]))p.days.push({day,tankers:+a[idx('n_tanker')],total:+a[idx('n_total')]});
 }
 return required([...ports.values()].filter(p=>p.days.length).map(({days,...p})=>{
  days.sort((a,b)=>a.day.localeCompare(b.day));
  const recent=days.slice(-8),latest=recent.pop();
  const mean=recent.length===7&&Date.parse(latest.day)-Date.parse(recent[0].day)===7*86400000?recent.reduce((s,d)=>s+d.tankers,0)/7:null;
  return {...p,...latest,mean,change:mean>0?Math.round(100*(latest.tankers/mean-1)):null};
 }));
}
export function ships(data,meta=[]){
 const names=new Map(meta.map(m=>[m.mmsi,m]));
 const result=[];
 for(const f of data.features){
  const [lon,lat]=f.geometry.coordinates,{timestampExternal:at,mmsi,sog:speed,cog:heading}=f.properties,m=names.get(mmsi);
  if(!valid(lat,lon)||!Number.isFinite(at)||!mmsi)continue;
  result.push({id:String(mmsi),name:m?.name?.trim()||String(mmsi),lat,lon,at,speed:speed<102.3?speed:null,heading:heading<360?heading:null,kind:m?.shipType>=80&&m.shipType<90?'Tanker':m?.shipType>=70&&m.shipType<80?'Cargo':'Other / unknown'});
 }
 return required(result).sort((a,b)=>b.at-a.at);
}
export function flights(data,area){
 if(!Array.isArray(data.ac)||!Number.isFinite(data.now))throw Error('Unexpected ADS-B response');
 return data.ac.filter(x=>valid(x.lat,x.lon)&&Number.isFinite(x.seen_pos)&&x.seen_pos<=90&&/^[A-Z]{3}\d/.test(x.flight?.trim())&&!(x.dbFlags&1)&&x.alt_baro!=='ground').map(x=>({area,id:x.hex,name:x.flight.trim(),lat:x.lat,lon:x.lon,at:Math.floor((data.now<1e12?data.now*1000:data.now)-1000*x.seen_pos),speed:x.gs,alt:x.alt_baro,heading:x.track}));
}
export function rss(xml){
 if(!/<(?:rss|feed)\b/i.test(xml))throw Error('Invalid XML feed');
 return [...xml.matchAll(/<(item|entry)\b[^>]*>([\s\S]*?)<\/\1>/gi)].map(([,_,s])=>{
  const lat=tag(s,'geo:lat'),lon=tag(s,'geo:long');
  return {title:tag(s,'title').slice(0,260),url:http(tag(s,'link')||clean(s.match(/<link[^>]+href="([^"]+)"/)?.[1])),at:Date.parse(tag(s,'pubDate')||tag(s,'updated')),type:tag(s,'gdacs:eventtype'),level:tag(s,'gdacs:alertlevel'),...(/^https?:\/\/(?:www\.)?(?:bbc|maritime-executive)\.co/.test(tag(s,'link'))?{summary:tag(s,'description').slice(0,300)}:{}),...(lat&&lon&&valid(+lat,+lon)?{lat:+lat,lon:+lon}:{})};
 }).filter(x=>x.title&&Number.isFinite(x.at)).sort((a,b)=>b.at-a.at).slice(0,160);
}
// Federal Reserve: rate decisions, projections, minutes of rate meetings, emergency lending and major bank rules. Routine notices are dropped.
const fedKeep=/FOMC statement|economic projections|Minutes of the Federal Open Market|discount rate (?:increase|decrease|change|action)|emergency|liquidity|lending (?:facility|program)|swap lines?|balance sheet|open market operations|unscheduled|intermeeting|stress test|capital (?:requirement|framework|rule|surcharge)|bank (?:failure|closure)|systemic/i,fedDrop=/tentative schedule|comment period|dollar thresholds?|technical|community bank leverage calculator|appoint|advisory council/i;
export const fed=xml=>rss(xml).filter(x=>fedKeep.test(x.title)&&!fedDrop.test(x.title));
export function nas(xml){
 const at=Date.parse(tag(xml,'Update_Time'));
 if(!Number.isFinite(at))throw Error('NAS update unavailable');
 return [...xml.matchAll(/<ARPT>([^<]+)<\/ARPT>([\s\S]*?)(?=<ARPT>|<\/Delay_type>)/g)].map(([,airport,r])=>({airport,reason:tag(r,'Reason'),avg:tag(r,'Avg'),at}));
}
export function register(data){return required(data.results.map(r=>({title:r.title,description:clean(r.abstract).slice(0,400),url:http(r.html_url),at:Date.parse(r.publication_date)})).filter(x=>Number.isFinite(x.at)))}
export function parseDayTime(day,code){
 const d=Date.parse(day+'T00:00:00Z');
 const dates=[-1,0,1].map(off=>{const t=new Date(d);t.setUTCDate(1);t.setUTCMonth(t.getUTCMonth()+off);t.setUTCDate(+code.slice(0,2));t.setUTCHours(+code.slice(2,4),+code.slice(4));return +t});
 return dates.sort((a,b)=>Math.abs(a-d)-Math.abs(b-d))[0];
}
export function advisories(html,day){
 if(!html.includes('ATCSCC ADVISORIES FOR '+day))throw Error('FAA list unavailable');
 const rows=[];
 for(const [,r] of html.matchAll(/<tr\b[^>]*>([\s\S]*?)<\/tr>/gi)){
  const link=r.match(/href="(\/adv\/adv_\w+\?adv_date=\d{8}&advn=(\d+))"/i);
  if(!link)continue;
  const cells=[...r.matchAll(/<td\b[^>]*>([\s\S]*?)<\/td>/gi)].map(m=>clean(m[1]));
  const clock=cells[4]?.match(/(\d\d:\d\d)$/)?.[1],raw=cells[3]||'',head=raw.match(/^ATCSCC ADVZY \d+ (\S+) \d+\/\d+\/\d+ /);
  // Live titles carry a header and no slashes: "ATCSCC ADVZY 104 DCC 12/26/26 ROUTE RQD /FL NAME: X CONSTRAINED AREA: Y VALID: Z".
  const title=(head?raw.slice(head[0].length):raw).replace(/\s*\/?\s*(NAME|CONSTRAINED AREA|VALID):/g,' / $1:').trim();
  if(!clock)continue;
  const times=title.match(/VALID:.*?(\d{6}) TO (\d{6})/i);
  rows.push({key:day+'-'+link[2],num:cells[0],element:[head?.[1],...cells.slice(1,3)].filter(Boolean).find(c=>/^[A-Z][A-Z0-9]{2,5}(?:\/Z[A-Z]{2})?$/.test(c)&&!c.startsWith('DCC'))?.split('/')[0],title,url:faa+link[1],at:Date.parse(day+'T'+clock+':00Z'),...(times?{start:parseDayTime(day,times[1]),end:parseDayTime(day,times[2])}:{})});
 }
 if(!rows.length&&/advn=/.test(html))throw Error('FAA list format changed');
 return rows;
}
export function detail(html){
 const body=html.match(/<pre[^>]*>([\s\S]*?)<\/pre>/i)?.[1]||'';
 return clean(body.match(/REMARKS:\s*([\s\S]*?)(?=ASSOCIATED RESTRICTIONS:|MODIFICATIONS:|ROUTES:|$)/i)?.[1]).slice(0,600);
}
// Labeled lines from the message body. Program notices have no REMARKS and carry their window only here.
// Airports and control areas a notice says flights leave from and go to. Its lines can break in the middle of a code, so spaces go first. Unclear lists are left out.
export function flow(body){
 const codes=s=>[...new Set((s.replace(/\s+/g,'').toUpperCase().match(/K[A-Z]{3}|CY[A-Z]{2}|CZ[A-Z]|Z[A-Z]{2}/g)||[]))].slice(0,60),traffic=body.match(/^[ \t]*INCLUDE TRAFFIC:([\s\S]*?)^[ \t]*[A-Z][A-Z \/]+:/im)?.[1];
 if(traffic){const part=traffic.replace(/\s+/g,'').split(/DEPARTURES?TO/i);if(part.length===2){const from=codes(part[0]),to=codes(part[1]);if(from.length&&to.length)return {from,to}}}
 const at=body.match(/^[ \t]*CTL ELEMENT:[ \t]*([A-Z]{3})[ \t]*$/im)?.[1],scope=body.match(/^[ \t]*DEP (?:SCOPE|FACILITIES INCLUDED)[^:\n]*:([\s\S]*?)(?=^[ \t]*[A-Z][A-Z .\/()-]+:|$(?![\s\S]))/im)?.[1];
 if(at&&scope&&!/^Z/.test(at)){const from=codes(scope).filter(c=>/^C?Z/.test(c));if(from.length)return {from,to:['K'+at]}}
 return undefined;
}
export function details(html,day){
 const body=(html.match(/<pre[^>]*>([\s\S]*?)<\/pre>/i)?.[1]||'').replace(/<[^>]*>/g,'').replace(/&nbsp;/g,' ');
 const line=k=>clean(body.match(new RegExp('^[ \\t]*'+k+':[ \\t]*(.*)$','im'))?.[1]).slice(0,200);
 const program=[['Reason','IMPACTING CONDITION'],['Average delay','AVERAGE DELAY'],['Maximum delay','MAXIMUM DELAY'],['Comments','COMMENTS']].map(([n,k])=>[n,line(k)]).filter(x=>x[1]).map(x=>x.join(': ')).join('. ');
 // Informational notices put their whole text under MESSAGE.
 // Free text sits under MESSAGE, before or after the other labels, so keep whatever is left once the known lines are removed.
 const message=clean(body.replace(/^[ \t]*ATCSCC ADVZY.*$/gim,'').replace(/^[ \t]*(?:EVENT TIME|CONSTRAINED FACILITIES|EFFECTIVE TIME|SIGNATURE|TMI ID):?[^\n]*(?:\n[ \t]*\d{6}\s*-\s*\d{6}[^\n]*)?/gim,'').replace(/^[ \t]*(?:\d{6}\s*-\s*\d{6}|\d\d\/\d\d\/\d\d\s+\d\d:\d\d.*)[ \t]*$/gm,'').replace(/^[ \t]*MESSAGE:/gim,'')).slice(0,600);
 // The period a program or event covers is more useful than the period its message is valid.
 const period=body.match(/(?:CUMULATIVE PROGRAM PERIOD|PROGRAM PERIOD|ARRIVALS ESTIMATED FOR|EVENT TIME):?\s*(\d\d)\/(\d{4})Z?\s*-\s*(\d\d)\/(\d{4})/i),effective=html.replace(/<[^>]*>|&nbsp;/g,' ').match(/EFFECTIVE TIME:?\s*(\d{6})\s*-\s*(\d{6})/i); // On the live page this sits in a table after the message.
 const window=period?[0,period[1]+period[2],period[3]+period[4]]:effective;
 const path=flow(body);
 return {remarks:detail(html)||program||message,...(path?{flow:path}:{}),reason:line('REASON')||undefined,extension:line('PROBABILITY OF EXTENSION')||undefined,changes:line('MODIFICATIONS')||undefined,
  ...(window?{from:parseDayTime(day,window[1]),until:parseDayTime(day,window[2])}:{})};
}
