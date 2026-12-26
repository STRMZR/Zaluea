// Where held or rerouted flights come from and go to, and what lies across those paths. Only places a notice names are used. AGPL-3.0-only.
import {A} from './places.mjs';
import {airport} from './plain.mjs';
import {eligible,safeURL} from '../hosted/data.mjs';
// Middle of each air traffic control area. Lines from an area start here, because the notice names no airport.
const Z={ZAB:['Albuquerque',35,-106.5],ZAU:['Chicago',41.8,-89.5],ZBW:['Boston',43.2,-71.8],ZDC:['Washington',37.6,-77.6],ZDV:['Denver',39.7,-104.6],ZFW:['Fort Worth',32.9,-98],ZHU:['Houston',29.6,-95],ZID:['Indianapolis',38.9,-85.5],ZJX:['Jacksonville',30.9,-82.4],ZKC:['Kansas City',38.6,-95.5],ZLA:['Los Angeles',34.7,-116.3],ZLC:['Salt Lake City',43.5,-111.5],ZMA:['Miami',26,-80.6],ZME:['Memphis',35.1,-90],ZMP:['Minneapolis',45,-95.5],ZNY:['New York',41,-75.2],ZOA:['Oakland',38,-121],ZOB:['Cleveland',41.6,-81.8],ZSE:['Seattle',46,-121],ZTL:['Atlanta',33.8,-84.2],CZY:['Toronto',44.5,-79.5],CZU:['Montreal',46,-73],CZE:['Edmonton',53.5,-113.5],CZV:['Vancouver',50.5,-120.5],CZW:['Winnipeg',50,-97.5],CZM:['Moncton',46.2,-65]};
const X={YYZ:['Toronto',43.68,-79.63],YUL:['Montreal',45.47,-73.74],YVR:['Vancouver',49.19,-123.18],YYC:['Calgary',51.11,-114.02],YEG:['Edmonton',53.31,-113.58],YOW:['Ottawa',45.32,-75.67],YHZ:['Halifax',44.88,-63.51],ORF:['Norfolk',36.89,-76.2],RIC:['Richmond',37.51,-77.32],BHM:['Birmingham',33.56,-86.75],SDF:['Louisville',38.17,-85.74],CVG:['Cincinnati',39.05,-84.66],CMH:['Columbus',39.99,-82.89],IND:['Indianapolis',39.72,-86.29],MEM:['Memphis',35.04,-89.98],GSO:['Greensboro',36.1,-79.94],CHS:['Charleston',32.9,-80.04],SAV:['Savannah',32.13,-81.2],BUF:['Buffalo',42.94,-78.73],ROC:['Rochester',43.12,-77.67],SYR:['Syracuse',43.11,-76.11],ALB:['Albany',42.75,-73.8],PVD:['Providence',41.72,-71.43],MKE:['Milwaukee',42.95,-87.9],OMA:['Omaha',41.3,-95.89],OKC:['Oklahoma City',35.39,-97.6],SAT:['San Antonio',29.53,-98.47],ABQ:['Albuquerque',35.04,-106.61],TUS:['Tucson',32.12,-110.94],BOI:['Boise',43.56,-116.22],SRQ:['Sarasota',27.4,-82.55],BCT:['Boca Raton',26.38,-80.11]};
// US states, for news that names one. A name gives an area, never a point.
const states=Object.fromEntries('Alabama:32.8,-86.8 Arizona:34.3,-111.7 Arkansas:34.8,-92.4 California:37.2,-119.7 Colorado:39,-105.5 Connecticut:41.6,-72.7 Georgia:32.7,-83.4 Idaho:44.4,-114.6 Illinois:40,-89.2 Indiana:39.9,-86.3 Iowa:42,-93.5 Kansas:38.5,-98.4 Kentucky:37.5,-85.3 Louisiana:31,-92 Maine:45.4,-69.2 Maryland:39,-76.8 Massachusetts:42.3,-71.8 Michigan:44.3,-85.4 Minnesota:46.3,-94.3 Mississippi:32.7,-89.7 Missouri:38.4,-92.5 Montana:47,-109.6 Nebraska:41.5,-99.8 Nevada:39.3,-116.6 New_Hampshire:43.7,-71.6 New_Jersey:40.2,-74.7 New_Mexico:34.4,-106.1 North_Carolina:35.5,-79.4 North_Dakota:47.4,-100.5 Ohio:40.3,-82.8 Oklahoma:35.6,-97.5 Oregon:43.9,-120.6 Pennsylvania:40.9,-77.8 South_Carolina:33.9,-80.9 South_Dakota:44.4,-100.2 Tennessee:35.9,-86.4 Texas:31.5,-99.3 Utah:39.3,-111.7 Vermont:44,-72.7 Virginia:37.5,-78.8 West_Virginia:38.6,-80.6 Wisconsin:44.6,-89.9 Wyoming:43,-107.5'.split(' ').map(s=>{const [n,p]=s.split(':');return [n.replace('_',' '),p.split(',').map(Number)]}));
const spot=c=>{if(Z[c])return {code:c,name:Z[c][0]+' area',lat:Z[c][1],lon:Z[c][2],area:true};const k=c.replace(/^[KC](?=[A-Z]{3}$)/,'');if(A[k])return {code:k,name:airport(k),lat:A[k][0],lon:A[k][1]};if(X[k])return {code:k,name:X[k][0],lat:X[k][1],lon:X[k][2]};return null};
const R=Math.PI/180;export const km=(a,b)=>{const x=Math.sin((b.lat-a.lat)*R/2)**2+Math.cos(a.lat*R)*Math.cos(b.lat*R)*Math.sin((b.lon-a.lon)*R/2)**2;return 12742*Math.asin(Math.min(1,Math.sqrt(x)))};
// Points along the shortest path over the globe.
export function arc(a,b,n=12){const v=p=>[Math.cos(p.lat*R)*Math.cos(p.lon*R),Math.cos(p.lat*R)*Math.sin(p.lon*R),Math.sin(p.lat*R)],p=v(a),q=v(b),w=Math.acos(Math.max(-1,Math.min(1,p[0]*q[0]+p[1]*q[1]+p[2]*q[2])))||1e-9;return Array.from({length:n+1},(_,i)=>{const t=i/n,s=Math.sin((1-t)*w)/Math.sin(w),u=Math.sin(t*w)/Math.sin(w),z=p.map((x,j)=>x*s+q[j]*u);return {t,lat:Math.atan2(z[2],Math.hypot(z[0],z[1]))/R,lon:Math.atan2(z[1],z[0])/R}})}
const thin=(list,gap)=>{const out=[];for(const p of list)if(!out.some(o=>km(o,p)<gap))out.push(p);return out};
// The two ends named by one notice.
export function ends(item){
 const f=item.flow;if(!f?.to?.length||!f.from?.length)return null;const to=thin(f.to.map(spot).filter(Boolean),150).slice(0,3);if(!to.length)return null;
 const all=f.from.map(spot).filter(p=>p&&to.every(t=>km(p,t)>150)),from=thin(all.sort((a,b)=>!!a.area-!!b.area),220).slice(0,22);return from.length?{to,from,total:all.length}:null;
}
const short=[[/\b(Z[A-Z]{2}|CZ[A-Z])\b(?: AREA \d+)? (?:REDUCED |AREA )?STAFFING/i,'is short of staff'],[/\b(CZ[A-Z]|Z[A-Z]{2}) REDUCED SYSTEM CAPACITY/i,'is handling fewer flights than normal']];
const words=r=>[r.title,r.article?.quote,r.article?.reply].filter(Boolean).join(' '),newsy=r=>/coverage$|^World news$|^Transport releases$|^Executive statements$/.test(r.role||''),tells=/\b(?:storms?|snow|blizzard|ice|tornado\w*|flood\w*|hurricane|wildfires?|smoke|volcan\w*|outage|closed|closure|shut\w*|evacuat\w*|crash\w*|explosion|drones?|missiles?|airspace|power cut|blackout|protests?|strike)\b/i;
// Everything on file that could trouble a flight and has a known position.
export function troubles(items,reports=[],now=Date.now()){
 const have=new Map(reports.map(r=>[r.id,r])),out=[],live=items.filter(r=>eligible(r,now)&&!/^cancel|^supersed/.test(r.status||''));
 for(const r of live){
  if(r.role==='FAA routing')for(const [re,what] of short){const c=r.remarks?.match(re)?.[1]?.toUpperCase();if(Z[c]&&!out.some(o=>o.code===c))out.push({code:c,id:r.id,kind:'control',title:Z[c][0]+' control center '+what,what,place:Z[c][0],lat:Z[c][1],lon:Z[c][2],reach:330,url:safeURL(r.url)})}
  else if(r.role==='Disaster alerts'&&Number.isFinite(r.lat)&&!/forest fire/i.test(r.title))out.push({id:r.id,kind:'hazard',title:r.title.replace(/^(\w+) /,'').replace(/^./,x=>x.toUpperCase()),lat:r.lat,lon:r.lon,reach:/earthquake/i.test(r.title)?150:300,url:safeURL(r.url)});
  else if(newsy(r)&&now-r.releasedAt<36*36e5){const w=words(have.get(r.id)||r);if(!tells.test(w))continue;const city=Object.keys(A).map(c=>[c,airport(c).split(',')[0]]).find(([,n])=>n.length>4&&!/airport$/.test(n)&&new RegExp('\\b'+n+'\\b').test(w)),st=Object.keys(states).find(s=>new RegExp('\\b'+s+'\\b').test(w));const p=city?A[city[0]]:st&&states[st];if(p)out.push({id:r.id,kind:'news',title:r.title,near:city?city[1]:st,lat:p[0],lon:p[1],reach:city?120:280,url:safeURL(r.url)})}
 }
 return out;
}
// Which of those lie across the paths. Trouble at either end is left out, because it is not on the way.
export function crossing(e,list){
 const lines=e.from.flatMap(a=>e.to.map(b=>arc(a,b)));
 return list.map(t=>{const hits=lines.filter(l=>l.some(p=>p.t>.12&&p.t<.88&&km(p,t)<t.reach)).length;return {...t,hits,share:hits/lines.length}}).filter(t=>t.hits&&e.to.every(b=>km(b,t)>t.reach*.8)).sort((a,b)=>b.hits-a.hits).slice(0,6);
}
export function routes(items,reports,now=Date.now()){
 const list=troubles(items,reports,now),out={},r2=x=>+x.toFixed(2),pt=p=>({name:p.name,lat:r2(p.lat),lon:r2(p.lon),...(p.area?{area:true}:{})});
 for(const r of items){if(!r.flow||!eligible(r,now)||/^cancel|^supersed/.test(r.status||'')||/PROPOSED|CNX/.test(r.title))continue;const e=ends(r);if(!e)continue;const cross=crossing(e,list.filter(t=>t.id!==r.id||t.kind==='control'));
  out[r.id]={to:e.to.map(pt),from:e.from.map(pt),total:e.total,cross:cross.map(({id,kind,title,near,what,place,lat,lon,url,hits,share})=>({id,kind,title,near,what,place,lat,lon,url,hits,share:+share.toFixed(2)}))}}
 return out;
}
