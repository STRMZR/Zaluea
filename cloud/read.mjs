// The lead picks news articles that matter, the manager reads the full text, and the lead reads it too and asks a follow-up. AGPL-3.0-only.
// Article text stays in memory. Only a word count and two short attributed quotes are ever saved, because the data branch is public.
import fs from 'node:fs';
import {feeds} from '../meridian/feeds.mjs';
import {eligible} from '../hosted/data.mjs';
const agent='MeridianPersonal/1.0',news=new Set(['World news','Maritime press','Executive statements','Transport releases','Shipping coverage','Energy coverage','Aviation coverage','Central bank']);
const bare=h=>h.replace(/^www\./,'');
// Only sites the watcher already follows. The BBC is left out until its rules for automated reading are confirmed; its feed summary is used instead.
const sites=new Set(['policy','transport','shipping','fed'].map(k=>bare(new URL(feeds[k]).hostname)));
const asset=/\b(?:tankers?|airports?|airspace|airlines?|flights?|aircraft|planes?|ports?|straits?|canal|ships?|shipping|vessels?|seafarers?|ferry|ferries|rail|trains?|pipelines?|refiner(?:y|ies)|oil|crude|fuel|gas|LNG|power grid|travel)\b/i;
const event=/\b(?:collid\w*|collision|strikes?|struck|attack\w*|seiz\w*|clos(?:ed|es|ure|ures)|suspend\w*|halt\w*|disrupt\w*|shut\w*|cancel\w*|delay\w*|sinks?|sank|capsiz\w*|fires?|explo\w*|block\w*|aground|divert\w*|missing|violat\w*|sanction\w*|outages?|protests?|evacuat\w*)\b/i;
const disaster=/\b(?:storms?|floods?|flooding|(?:earth)?quakes?|cyclones?|hurricanes?|typhoons?|volcan\w*|eruption|landslides?|wildfires?|tsunami)\b/i;
const promo=/\b(?:awards?|awarded|appoints?|joins|acquires|orders? from|secures order|financing|scholarship|MOU|verification|anniversary|grant|holidays from|moderniz\w*|contracted|signs with)\b/i;
const readable=u=>{try{return sites.has(bare(new URL(u).hostname))}catch{return false}};
export const interest=r=>!news.has(r.role)?0:(r.priority>=1?2:0)+(asset.test(r.title)?1:0)+(event.test(r.title)?1:0)+(disaster.test(r.title)?2:0)-(promo.test(r.title)?3:0);
// What the lead wants read next: strong headlines from the last day that nobody has read yet.
export function wanted(reports,items,now=Date.now(),limit=4,extra=()=>0){
 const score=r=>interest(r)+(news.has(r.role)?extra(r):0);
 const have=new Map(reports.map(r=>[r.id,r]));
 return items.map(x=>have.get(x.id)||x).filter(r=>score(r)>=2&&(!/ coverage$/.test(r.role)||readable(r.url))&&eligible(r,now)&&now-r.releasedAt<864e5&&(!r.article||r.article.basis==='none'&&r.article.tries<3)).sort((a,b)=>score(b)-score(a)||b.releasedAt-a.releasedAt).slice(0,limit);
}
// robots.txt, longest matching rule wins. Unclear answers count as no.
export function allowed(robots,path){
 if(/text and data mining|\bTDM\b|machine learning|artificial intelligence/i.test(robots.split('\n').filter(l=>/^\s*#/.test(l)).join(' ')))return false;
 const groups=[];let g,open=false;
 for(const raw of robots.split('\n')){
  const m=raw.replace(/#.*/,'').match(/^\s*([\w-]+)\s*:\s*(.*?)\s*$/);if(!m)continue;const k=m[1].toLowerCase(),v=m[2];
  if(k==='user-agent'){if(!open)groups.push(g={names:[],rules:[]});g.names.push(v.toLowerCase());open=true}
  else if(k==='allow'||k==='disallow'){open=false;if(g&&v)g.rules.push([k,v])}
  else if(k!=='sitemap')open=false;
 }
 const mine=groups.filter(x=>x.names.some(n=>n!=='*'&&n&&agent.toLowerCase().startsWith(n))),use=mine.length?mine:groups.filter(x=>x.names.includes('*'));
 let best=['allow',-1];
 for(const [k,v] of use.flatMap(x=>x.rules)){const re=new RegExp('^'+v.replace(/[.+?^${}()|[\]\\]/g,'\\$&').replace(/\*/g,'.*').replace(/\\\$$/,'$'));if(re.test(path)&&(v.length>best[1]||v.length===best[1]&&k==='allow'))best=[k,v.length]}
 return best[0]==='allow';
}
const entity={amp:'&',lt:'<',gt:'>',quot:'"',apos:"'",nbsp:' ',rsquo:'’',lsquo:'‘',rdquo:'”',ldquo:'“',ndash:'–',mdash:' - ',hellip:'…',deg:'°',eacute:'é'};
const text=h=>h.replace(/<br\s*\/?>/gi,' ').replace(/<[^>]+>/g,'').replace(/&#(x?)([\da-f]+);/gi,(m,x,n)=>{const c=parseInt(n,x?16:10);return c>0&&c<0x110000?String.fromCodePoint(c):' '}).replace(/&(\w+);/g,(m,n)=>entity[n]??' ').replace(/\s+/g,' ').trim();
// The story is the longest run of real paragraphs that sit close together. Menus, sign-up boxes and related stories fall outside it.
export function story(html){
 const h=html.replace(/<!--[\s\S]*?-->/g,'').replace(/<(script|style|nav|aside|footer|header|form|figure|noscript|svg)\b[\s\S]*?<\/\1>/gi,m=>' '.repeat(Math.min(m.length,200)));
 let runs=[],end=-1e9;
 for(const m of h.matchAll(/<p\b[^>]*>([\s\S]*?)<\/p>/gi)){
  const t=text(m[1]);if(t.length<60||!/[.!?]["”’]?$/.test(t)||/subscribe|newsletter|cookies|all rights reserved|sign up|opinions expressed/i.test(t))continue;
  if(m.index-end>1500)runs.push([]);runs.at(-1).push(t);end=m.index+m[0].length;
 }
 return runs.sort((a,b)=>b.join('').length-a.join('').length)[0]||[];
}
export function sentences(paragraphs){return paragraphs.flatMap(p=>p.replace(/\b(Mr|Mrs|Ms|Dr|Gen|Adm|Capt|Lt|Col|Sen|Rep|Gov|St|No|vs|approx|U\.S|U\.K|a\.m|p\.m|[A-Z])\./g,'$1\u0001').split(/(?<=[.!?]["”’]?)\s+(?=["“‘]?[A-Z0-9])/).map(s=>s.replace(/\u0001/g,'.').trim())).filter(s=>s.length>30)}
const effect=/\b(?:clos(?:ed|es|ure|ing)|halt(?:ed|s|ing)|suspend(?:ed|s|ing)|suspension|divert(?:ed|s|ing)|delay(?:ed|s)|cancel(?:l?ed|lations?)|evacuat\w+|blocked|blockade|reopen\w*|resum(?:ed|es|ing)|disrupt\w+|shut ?down|out of service|aground|grounded|rerout\w+|stranded)\b/i;
const harm=/\b(?:injur\w+|killed|dead|died|missing|damaged?|leak\w*|spill\w*|fire|sank|capsized|collid\w+|collision|explo\w+|seized|attack\w*|struck)\b/i;
const cause=/\b(?:because|caused? by|due to|investigat\w+|blamed|claimed responsibility|cause of|result of)\b/i;
const ahead=/\b(?:expected to|is due to|are due to|until|scheduled|plans? to|will (?:be|remain|resume|continue|reopen))\b/i;
const negative=/\b(?:no|not|never|without|denied|avoided)\b|n['’]t\b/i,words=s=>s.split(/\s+/).length;
// Important only when a quoted line states a stoppage, closure or delay in a story about transport or energy.
export const matters=(title,quotes)=>asset.test(title)&&quotes.some(s=>s&&effect.test(s)&&!negative.test(s));
const asks=[[effect,'what is closed, stopped or delayed'],[cause,'why it happened'],[ahead,'what happens next'],[harm,'who was hurt or what was damaged']];
// The manager and the lead each work from the whole article. The optional model only chooses between real sentences.
export async function study(r,paragraphs,model,spend=()=>{}){
 const all=sentences(paragraphs),n=paragraphs.join(' ').split(/\s+/).length,fit=all.filter(s=>words(s)<=26&&!/^(?:and|but|he|she|they|it|this|that|these|those)\b/i.test(s)&&(s.match(/["“”]/g)||[]).length%2===0),pool=fit;
 if(!pool.length)return null;
 const head=new Set((r.title.toLowerCase().match(/[a-z]{4,}/g)||[]).map(w=>w.slice(0,5))),repeats=s=>{let k=0;for(const w of head)if(s.toLowerCase().includes(w))k++;return head.size&&k/head.size>=.5};
 const place=new Map(all.map((s,i)=>[s,i])),score=s=>(effect.test(s)?3:0)+(harm.test(s)?2:0)+(asset.test(s)?1:0)+(/\d/.test(s)?.5:0)+Math.max(0,2-place.get(s)/3)-(repeats(s)?2:0); // A line that only repeats the headline adds nothing.
 let picks=0;const choose=async(role,list)=>{if(model&&list.length>1)try{spend();const i=await model.select(role,list);if(list[i]){picks++;return list[i]}}catch{}return list[0]};
 const ranked=[...pool].sort((a,b)=>score(b)-score(a)),main=await choose('manager',ranked.slice(0,4));
 // The lead asks about the first thing the manager's line leaves out.
 const gap=asks.find(([re])=>!re.test(main)&&all.some(s=>re.test(s)))||asks.find(([re])=>!re.test(main))||asks[2];
 const found=ranked.filter(s=>s!==main&&gap[0].test(s)).slice(0,4),reply=found.length?await choose('lead',found):'',open=all.some(s=>s!==main&&gap[0].test(s));
 return {basis:'full',words:n,quote:main,ask:gap[1],reply,open,picks};
}
const rules=new Map();
async function page(url,get){
 const u=new URL(url);if(u.protocol!=='https:'||!sites.has(bare(u.hostname)))return {skip:true};
 if(!rules.has(u.origin))rules.set(u.origin,get(u.origin+'/robots.txt').then(r=>r.status===404?'':r.ok?r.text():Promise.reject(Error('robots '+r.status))));
 if(!allowed(await rules.get(u.origin),u.pathname+u.search))return {skip:true};
 const r=await get(url);if(!r.ok)throw Error('HTTP '+r.status);if(bare(new URL(r.url||url).hostname)!==bare(u.hostname))throw Error('Moved to another site');
 const b=await r.text();if(b.length>5e6)throw Error('Size limit');return {html:b};
}
const fetcher=u=>fetch(u,{signal:AbortSignal.timeout(15000),headers:{'User-Agent':agent}});
export async function readArticle(r,{summary='',model,spend,get=fetcher}={}){
 const at=Date.now(),brief=summary&&words(summary)<=45?{basis:'summary',at,quote:summary}:null;
 try{
  const p=await page(r.url,get);if(p.skip)return brief||{basis:'none',at,tries:3,why:'closed to automated reading'};
  const s=await study(r,story(p.html),model,spend);if(!s)throw Error('No article text found');return {...s,at};
 }catch(e){const tries=(r.article?.tries||0)+1;return tries>=3&&brief||{basis:'none',at,tries,why:String(e.cause?.code||e.message).slice(0,80)}}
}
// The whole article for the writing model, from the same permitted sites and under the same robots.txt check. Held in memory only.
export async function fullText(r,get=fetcher){try{if(!readable(r.url))return [];const p=await page(r.url,get);return p.skip?[]:story(p.html)}catch{return []}}
if(process.argv[1]===new URL(import.meta.url).pathname){ // Tells the workflow whether anything is worth reading in this run.
 const load=(f,d)=>{try{return JSON.parse(fs.readFileSync(process.argv[2]+'/'+f,'utf8'))}catch{return d}};
 process.exit(wanted(load('reports.json',[]),load('current.json',{items:[]}).items).some(r=>{try{return sites.has(bare(new URL(r.url).hostname))}catch{return false}})?0:1);
}
