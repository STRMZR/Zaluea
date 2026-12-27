// Turns coded notices into plain sentences with fixed rules. No model. Every fact comes from a parsed field, and source wording is quoted as written.
import {matters} from './read.mjs';
import {owner,weigh} from './macro.mjs';
const city={ATL:'Atlanta',BOS:'Boston',BWI:'Baltimore',CLT:'Charlotte',DCA:'Washington Reagan',DEN:'Denver',DFW:'Dallas-Fort Worth',DTW:'Detroit',EWR:'Newark',FLL:'Fort Lauderdale',HNL:'Honolulu',IAD:'Washington Dulles',IAH:'Houston Intercontinental',JFK:'New York JFK',LAS:'Las Vegas',LAX:'Los Angeles',LGA:'New York LaGuardia',MCO:'Orlando',MDW:'Chicago Midway',MIA:'Miami',MSP:'Minneapolis',ORD:"Chicago O'Hare",PBI:'West Palm Beach',PHL:'Philadelphia',PHX:'Phoenix',RSW:'Fort Myers',SAN:'San Diego',SEA:'Seattle',SFO:'San Francisco',SLC:'Salt Lake City',TEB:'Teterboro, New Jersey',TPA:'Tampa',APF:'Naples, Florida',SUA:'Stuart, Florida',ASE:'Aspen, Colorado',EGE:'Eagle-Vail, Colorado',TEX:'Telluride, Colorado',RIL:'Rifle, Colorado',HDN:'Steamboat Springs, Colorado',FMY:'Fort Myers Page Field',HPN:'White Plains, New York',OPF:'Miami-Opa Locka',BNA:'Nashville',MSY:'New Orleans',AUS:'Austin',HOU:'Houston Hobby',DAL:'Dallas Love Field',RDU:'Raleigh-Durham',PIT:'Pittsburgh',CLE:'Cleveland',STL:'St. Louis',MCI:'Kansas City',PDX:'Portland, Oregon',OAK:'Oakland',SJC:'San Jose',SMF:'Sacramento',SNA:'Orange County',BUR:'Burbank',JAX:'Jacksonville',SJU:'San Juan',BDL:'Hartford'};
const center={ZAB:'Albuquerque',ZAN:'Anchorage',ZAU:'Chicago',ZBW:'Boston',ZDC:'Washington',ZDV:'Denver',ZFW:'Fort Worth',ZHN:'Honolulu',ZHU:'Houston',ZID:'Indianapolis',ZJX:'Jacksonville',ZKC:'Kansas City',ZLA:'Los Angeles',ZLC:'Salt Lake City',ZMA:'Miami',ZME:'Memphis',ZMP:'Minneapolis',ZNY:'New York',ZOA:'Oakland',ZOB:'Cleveland',ZSE:'Seattle',ZSU:'San Juan',ZTL:'Atlanta',CZY:'Toronto',CZU:'Montreal',CZE:'Edmonton',CZV:'Vancouver',CZW:'Winnipeg',CZM:'Moncton'};
const word={SATS:'nearby airports',FL:'Florida',NE:'the Northeast',TX:'Texas',NY:'New York',DC:'Washington',GA:'private aircraft',PROPS:'(propeller)',NYSATS:'New York area smaller airports',BCT:'Boca Raton',CAPS:'altitude limits',TTZP:'Trinidad area',FLORIDA:'Florida',CARIBBEAN:'Caribbean',MIDWEST:'Midwest',NORTHEAST:'the Northeast',LAKE:'Lake',ERIE:'Erie',GULF:'Gulf',TPA:'Tampa'};
const common=new Set('AND AREA COUNTRY DEEP EAST ESCAPE HOLIDAY JETS LIGHT METRO NO NORTH ROUTES SKI SOUTH TO VIA VOLUME WATER WEST'.split(' '));
const list=a=>a.length<2?a.join(''):a.slice(0,-1).join(', ')+' and '+a.at(-1),up=s=>s.charAt(0).toUpperCase()+s.slice(1);
export const airport=c=>city[c]||c+' airport';
const pt=(t,o)=>new Date(t).toLocaleString('en-US',{timeZone:'America/Los_Angeles',...o});
export const time=t=>pt(t,{month:'short',day:'numeric',hour:'numeric',minute:'2-digit'})+' Pacific';
const span=n=>{n=Math.round(n);const h=Math.floor(n/60),m=n%60;return [h&&h+(h===1?' hour':' hours'),(m||!h)&&m+(m===1?' minute':' minutes')].filter(Boolean).join(' ')};
const reasons=[[/STAFF/i,'short staffing'],[/WIND/i,'wind'],[/THUNDER/i,'thunderstorms'],[/LOW (?:CEIL|VIS)/i,'low clouds or visibility'],[/SNOW|ICE/i,'snow or ice'],[/WEATHER|\bWX\b/i,'weather'],[/COMPACTED/i,'too many flights at once'],[/VOL/i,'heavy traffic'],[/EQUIP/i,'equipment'],[/RUNWAY|\bRWY\b/i,'runway limits']];
const reason=s=>reasons.find(([re])=>re.test(s||''))?.[1]||'';
export const route=n=>up(n.replace(/^FCA\w*:/,'').replace(/_(?:PARTIAL|MODIFIED|RQD)(?=_|$)/g,'').replace(/_\d+$/,'').replace(/\b([A-Z]{3})_([A-Z]{3})(?=_VIA)/,(m,a,b)=>city[a]&&city[b]?a+'_AND_'+b:m)
 .split('_').map(w=>(w!=='SUA'&&city[w])||center[w]&&center[w]+' area'||word[w]||(common.has(w)?w.toLowerCase():w)).join(' ').replace(/\barea area\b/g,'area'));
const quote=s=>s?' The notice says: “'+s.replace(/[“”]/g,'"')+'”':'';
const filler=/^(?:SEE (?:THE )?DYNAMIC LIST|(?:EXTENDS\/)?REPLACES|EXTENDS|FOR FLIGHTS CAPTURED)/i;
// One unbroken stretch of the source, starting at the first sentence that says something.
const excerpt=m=>{const s=m.match(/[^.!?]+[.!?]*\s*/g)||[],i=s.findIndex(x=>!filler.test(x.trim()));if(i<0)return '';let out=s[i];for(const x of s.slice(i+1)){if(out.length+x.length>260||filler.test(x.trim()))break;out+=x}return out.trim().slice(0,600)};
export function plain(r){
 const t=(r.title||'').replace(/\s*[-–]\s*(?:Xinhua|Reuters|AP|AFP|Bloomberg)\s*$/i,''),m=r.remarks||'',until=r.ends?' In effect until '+time(r.ends)+'.':'',said=r.by==='qwen'&&r.report&&m.includes(r.report)&&!filler.test(r.report)?r.report:excerpt(m);
 if(r.role==='FAA routing'){
  const code=t.match(/^(\w+) · /)?.[1],body=t.replace(/^\w+ · /,''),avg=+(m.match(/Average delay: (\d+)/)?.[1]||0),max=+(m.match(/Maximum delay: (\d+)/)?.[1]||0),why=reason(m.match(/Reason: ([^.]*)/)?.[1]),proposed=/\bPROPOSED\b/.test(t);
  const note=m.match(/Comments: (.*)$/)?.[1],tail=(why?' Reason given: '+why+'.':'')+(avg?' Average delay '+span(avg)+(max?', longest '+span(max):'')+'.':'')+(until||' No end time was published.')+quote(note?.length>30?note:'');
  if(/GROUND DELAY/.test(body))return proposed?{headline:'Possible delays into '+airport(code),text:'The FAA has proposed holding flights to '+airport(code)+' at their departure airports. It is not in force.'+tail}:{headline:'Flights to '+airport(code)+' are being held',text:'Flights to '+airport(code)+' are waiting at their departure airports to space out arrivals.'+tail,delay:avg||undefined,where:airport(code),code};
  if(/GROUND STOP/.test(body))return {headline:(proposed?'Possible ground stop for ':'Flights to ')+airport(code)+(proposed?'':' are stopped'),text:proposed?'The FAA has proposed a ground stop. It is not in force.'+tail:'Flights to '+airport(code)+' may not leave their departure airports for now.'+tail,where:airport(code),code,stop:!proposed};
  if(/AIRSPACE FLOW/.test(body))return {headline:(proposed?'Possible limits':'Limits')+' on flights crossing area '+code+(avg>=60?': average delay '+span(avg):''),stop:!proposed&&avg>=60,text:(proposed?'The FAA has proposed limiting':'The FAA is limiting')+' how many flights cross a marked area it calls '+code+'. The list does not say where that area is.'+(proposed?' It is not in force.':'')+tail};
  const n=t.match(/NAME: (.+?)(?: \/ |$)/)?.[1];
  if(n){const act=t.match(/\b(RQD|RMD|PLN|FYI)\b/)?.[1],zones=(t.match(/CONSTRAINED AREA: (.+?)(?: \/ VALID|$)/)?.[1]||'').split('/').map(z=>center[z.trim()]).filter(Boolean);
   return {headline:({RMD:'Suggested route: ',PLN:'Planned route: ',FYI:'Route information: '}[act]||'Required route: ')+route(n),text:({RMD:'The FAA suggests set routes for these flights.',PLN:'The FAA is planning set routes for these flights. This is not in force.',FYI:'The FAA published route information for these flights.'}[act]||'These flights must use routes set by the FAA.')+(zones.length?' Air traffic centers involved: '+list(zones)+'.':'')+until+quote(said)}}
  const v=t.match(/VOLCANIC ACTIVITY BULLETIN - (.+)/)?.[1];
  if(v)return {headline:'Volcano notice for pilots: '+up(v.toLowerCase()),text:'The FAA passed on a bulletin about this volcano. The list does not say how active it is.'+quote(m)};
  const head=up(body.replace(/_(?:RQD|FYI)$/,'').replace(/_/g,' ').toLowerCase()).replace(/\bmco\b/i,'Orlando').replace(/\bnatots\b/i,'North Atlantic tracks').replace(/\bla basin\b/i,'Los Angeles area').replace(/\bz[a-z]{2}\b/gi,z=>center[z.toUpperCase()]?center[z.toUpperCase()]+' center':z).replace(/\b(florida|denver|mexico)\b/g,up).replace(/\bus\b/i,'US').replace(/\b(nrp|ttca)\b/i,x=>x.toUpperCase());
  const wait=/DELAYS/.test(t)?+(m.match(/(?:UP TO|\d+ TO|IN EXCESS OF|OVER) (\d+) MINUTES/)?.[1]||0):0,over=/(?:IN EXCESS OF|OVER) \d+ MINUTES/.test(m);
  return {headline:up(head)+(wait>=30?(over?': over ':': up to ')+span(wait):''),stop:wait>=60,text:(m?until.trim()+quote(m.slice(0,500)):'The FAA list gives only this title. Open the source for details.'+until).trim()};
 }
 if(r.role==='Airport disruptions'){
  const [code,why='',avg]=t.split(' · '),name=airport(code),long=avg?.match(/(?:(\d+) hours?)?(?: and )?(?:(\d+) minutes?)? average/),mins=long?(+long[1]||0)*60+(+long[2]||0):0;
  if(why.startsWith('!')){const d=why.match(/(\d{10})-(\d{10})/)?.[2],end=d&&Date.UTC(2000+ +d.slice(0,2),d.slice(2,4)-1,+d.slice(4,6),+d.slice(6,8),+d.slice(8,10)),who=/V-22|F-35/.test(why)?why.match(/V-22|F-35/)[0]+' vertical landings':/NON SKED TRANSIENT GA/.test(why)?'visiting private aircraft without permission':'';
   return {headline:name+': '+(who?'closed to '+who:'airport restriction'),text:(who?'This does not close the airport to airline flights.':'See the notice for who is affected.')+(end?' It runs to '+pt(end,{month:'short',day:'numeric',year:'numeric'})+'.':'')+quote(why)}}
  return {headline:'FAA status: '+name+(mins?' delays average '+span(mins):' traffic limits'),text:'FAA airport status lists '+name+'.'+(reason(why)?' Reason given: '+reason(why)+'.':' Reason given: “'+why+'”.')+(mins?' Average delay '+span(mins)+'.':' No delay length is listed.'),where:name,code,status:mins};
 }
 const alert=t.match(/^(Green|Orange|Red) (.+)/);
 if(alert&&r.role==='Disaster alerts'||alert&&r.role==='Cyclones')return {headline:up(alert[2].replace(/ \(Magnitude ([\d.]+)M?, Depth: ?([\d.]+)km\)/,', magnitude $1').replace(/ \d\d\/\d\d\/\d{4}.*$/,'').replace(/ (?:notification|alert)\b/,'')),text:'GDACS rates this '+alert[1].toLowerCase()+', its '+{Green:'lowest',Orange:'middle',Red:'highest'}[alert[1]]+' alert level.'+quote(t)};
 const a=r.article;
 if(a?.basis==='full')return {headline:t,stop:matters(t,[a.quote,a.reply]),text:'The manager read the full article ('+a.words+' words). It says: “'+a.quote.replace(/[“”]/g,'"')+'”'};
 if(a?.basis==='summary')return {headline:t,stop:matters(t,[a.quote]),text:'From the publisher\'s own summary, not the full article: “'+a.quote.replace(/[“”]/g,'"')+'”'};
 if(a&&a.tries>=3)return {headline:t,text:'Headline only. The article could not be read automatically.'};
 if(r.role==='Leader posts')return {headline:t,text:m};
 if(r.role==='Leader statements')return {headline:t,text:m+' This is the press reporting what was said. The post or speech itself was not read.'};
 if(/^Early report/.test(r.remarks||''))return {headline:t,text:m};
 if(/ coverage$/.test(r.role))return {headline:t,text:m+' Several outlets can still be repeating one original report, so this means widely reported, not confirmed.'};
 if(r.role==='Central bank')return {headline:t,text:(m||'Published by the Federal Reserve.')+' Open the source for the decision itself.'};
 if(['Regional press','Official statements','Sanctions and export controls','Company data','Canal notices'].includes(r.role))return {headline:t,text:m+(r.role==='Regional press'?' This is one publisher\'s account, and only the headline was read.':'')};
 if(['World news','Maritime press','Executive statements','Transport releases'].includes(r.role)&&!m)return {headline:t,text:'Headline only. The watcher has not read the article.'};
 return {headline:t,text:said||t};
}
const urgent=(r,p)=>r.priority>=2||p.stop||p.delay>=60;
// Adds wording, plus questions and links that a source field can answer.
export function present(reports,items,search=null){
 // An early report that has since been confirmed takes the newer wording.
 const latest=new Map(items.map(x=>[x.id,x]));reports=reports.map(r=>/^Early report/.test(r.remarks||'')&&latest.get(r.id)?.remarks?{...r,remarks:latest.get(r.id).remarks}:r);
 // A story can turn out to be older than first thought. Publishers that refresh their own time never make it younger; the news index is followed both ways.
 reports=reports.map(r=>latest.get(r.id)?.releasedAt<r.releasedAt||/coverage$/.test(r.role)&&latest.get(r.id)?.releasedAt?{...r,releasedAt:latest.get(r.id).releasedAt}:r);
 const rows=reports.map(r=>({r,p:plain(r)})),status=new Map(items.filter(x=>x.role==='Airport disruptions').map(x=>[x,plain(x)]).filter(([,p])=>p.status).map(([x,p])=>[p.code,{x,p}])),here=new Set(reports.map(r=>r.id)),spots=new Map(items.filter(x=>x.area).map(x=>[x.id,{place:x.place,lat:x.lat,lon:x.lon,area:true}]));
 return rows.map(({r,p})=>{
  r={...r};delete r.outlets;
  const talk=[],links=[];
  if(r.was?.num){const kept=!r.was.ends||!r.ends||r.was.ends===r.ends;talk.push({from:'lead',to:r.track,q:'What changed from FAA advisory '+r.was.num+'?',a:(r.was.basis==='same name'?'It has the same name, so it appears to replace it. ':'It replaces it. ')+(kept?'The published end time did not change.':'The end time moved from '+time(r.was.ends)+' to '+time(r.ends)+'.')})}
  if(p.delay>=60){const s=status.get(p.code);talk.push({from:'lead',to:s?'airports':r.track,q:'Does FAA airport status also show the '+p.where+' delay?',a:s?'Yes. It lists an average of '+span(s.p.status)+'; the notice said '+span(p.delay)+' when it was posted. Both come from the FAA, so this counts as one source.':'No matching entry in the latest check.',url:s?s.x.url:r.url});if(s&&here.has(s.x.id))links.push({id:s.x.id,why:'The same airport in two FAA lists. This is one source.'})}
  const a=r.article;let review;
  if(a?.basis==='full'){
   talk.push({from:'lead',to:r.track,q:'I want “'+r.title.slice(0,110)+'” read in full. What stands out?',a:'“'+a.quote+'”',at:a.at,done:a.at+1},{from:'lead',to:r.track,q:'I read it too. Does it say '+a.ask+'?',a:a.reply?'Yes: “'+a.reply+'”':a.open?'It touches on that. Open the source for the wording.':'I found nothing on that in the article.',at:a.at+2,done:a.at+3});
   review='Read in full by the manager and the lead.'+(a.reply?' On '+a.ask+': “'+a.reply+'”':'')+' This is one publisher\'s account.';
  }
  // For major events the lead checks how many outlets carry the story, and whether anyone denies it.
  const net=search?.done?.['ev:'+r.id],out=net?.at?net.outlets:0;if(net?.at&&(out>=2||net.denial))review=[review,out>=2?'Searched the web: '+out+' outlets carry this.':'',net.denial?'One report disputes it: “'+net.denial.title+'” ('+net.denial.domain+').':''].filter(Boolean).join(' ');
  if(out)r={...r,outlets:out};
  return {...r,...spots.get(r.id),track:owner(r,r.track),review,headline:p.headline.slice(0,140),text:p.text.slice(0,900),...(p.where?{place:p.where}:{}),delay:p.delay,level:urgent(r,p)?'important':'routine',impact:weigh({...r,delay:p.delay||p.status}),links,talk:talk.map(m=>({url:r.url,...m,ref:r.id,at:m.at||r.at,done:m.done||r.at+1}))};
 });
}
