// The app's own searchable index of world news headlines, one small file a day, made from the GDELT files it already downloads. Headlines and links only. AGPL-3.0-only.
import fs from 'node:fs';
import {voice} from './voices.mjs';
const day=864e5,min=6e4;
const subject=/\b(?:oil|crude|brent|opec\+?|gasoline|diesel|natural gas|lng|propane|coal|refiner\w+|pipelines?|electricity|power grid|copper|nickel|aluminum|aluminium|iron ore|steel|lithium|rare[- ]earths?|uranium|gold prices?|silver prices?|zinc|mining|wheat|corn|soybeans?|rice|palm oil|coffee|cocoa|sugar|grain|fertili[sz]er|crops?|harvest|lumber|treasury yields|bond yields|dollar|euro|sterling|yen|yuan|won|rupee|rupiah|peso|lira|rand|shekel|brazilian real|currency|central bank|interest rates?|inflation|recession|gdp|imf|default|tariffs?|sanctions?|export controls?|trade (?:deal|war|talks)|embargo|semiconductors?|chipmakers?|tsmc|nvidia|factory|supply chains?|tankers?|cargo ships?|container ships?|shipping|strait|canal|red sea|hormuz|houthi\w*|ports? (?:strike|closed|closure)|airspace|air traffic|faa|airports? (?:delays?|closed|closure|chaos)|flight (?:delays?|cancellations?)|flights? (?:delayed|cancel\w+|grounded|suspended)|airlines?|nato|missiles?|drones?|air ?strikes?|ceasefire|troops|invasion|nuclear|coup|martial law|earthquake|hurricane|typhoon|cyclone|volcano)\b/i;
const junk=/\b(?:football|soccer|cricket|nba|nfl|nhl|mlb|rugby|golf|tennis|playoffs?|touchdown|quarterback|box office|movie|film|album|celebrity|recipe|horoscope|lottery|obituary|wedding|bitcoin|crypto\w*|ethereum|price target|stock (?:rating|position)|shares (?:sold|bought|acquired)|insider|dividend|earnings call|q[1-4] 20\d\d|market size|cagr|webinar|coupon|deals? of the day|video game|nintendo|playstation)\b/i;
export const keep=t=>t.length>=25&&t.length<=200&&(subject.test(t)&&!junk.test(t)||!!voice(t))&&!/\bM ?[0-5]\.\d\b/.test(t);
const plain=t=>t.toLowerCase().replace(/[^a-z0-9]+/g,' ').trim(),stampDay=t=>new Date(t).toISOString().slice(0,10),stamp=t=>new Date(t).toISOString().replace(/\D/g,'').slice(0,14);
// Rows are [title, site, link, time in minutes, how many sites ran the same headline].
export function add(shards,rows,perDay=7000){
 const maps={};for(const r of rows){const d=stampDay(r.at),list=shards[d]??=[];const m=maps[d]??=new Map(list.map(x=>[plain(x[0]),x]));const k=plain(r.t),was=m.get(k);if(was){if(was[1]!==r.d)was[4]=Math.min(99,was[4]+1);continue}if(list.length>=perDay)continue;const row=[r.t,r.d,r.u.length>220?'':r.u,Math.round(r.at/min),1];list.push(row);m.set(k,row)}return shards;
}
export const rowsOf=list=>list.map(([title,domain,url,at,copies])=>({title,domain,url,at:at*min,copies}));
export function load(dir,from=0,to=Infinity){const out=[];try{for(const f of fs.readdirSync(dir+'/news').sort()){const t=Date.parse(f.slice(0,10));if(!/^\d{4}-\d\d-\d\d\.json$/.test(f)||t+day<from||t>to)continue;out.push(...rowsOf(JSON.parse(fs.readFileSync(dir+'/news/'+f,'utf8'))))}}catch{}return out.filter(r=>r.at>=from&&r.at<=to)}
export function save(dir,rows,now=Date.now(),days=9){
 fs.mkdirSync(dir+'/news',{recursive:true});const need=[...new Set(rows.map(r=>stampDay(r.at)))],shards={};for(const d of need)try{shards[d]=JSON.parse(fs.readFileSync(dir+'/news/'+d+'.json','utf8'))}catch{shards[d]=[]}
 add(shards,rows);for(const d of need)fs.writeFileSync(dir+'/news/'+d+'.json',JSON.stringify(shards[d]));for(const f of fs.readdirSync(dir+'/news'))if(Date.parse(f.slice(0,10))<now-days*day)fs.unlinkSync(dir+'/news/'+f);
}
// The past week is filled in once, a few files at a time, so searches have history from the first day.
export function backlog(s,now=Date.now(),days=8,every=3){
 if(s.todo)return s.todo;const end=Math.floor((now-6*36e5)/(15*min))*15*min,out=[];for(let t=end;t>now-days*day;t-=every*36e5)out.push(stamp(t));return s.todo=out;
}
