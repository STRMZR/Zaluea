// What a short list of powerful people say in public. Posts are read directly where that is free and allowed. X charges for every post read, so
// words posted there count only once the press reports them. Fixed rules, the same for everyone on the list. AGPL-3.0-only.
import {named} from './world.mjs';
import {topical} from './macro.mjs';
// Name shown, how headlines write it, and how far this person's words can reach: 3 worldwide, 2 a large economy, 1 one market.
// No job titles here: offices change hands, and a wrong title would be worse than none.
export const people=[['Trump','Trump',3],['Vance','Vance',2],['Musk','Musk',1],['Bessent','Bessent',2],['Rubio','Rubio',2],['Hegseth','Hegseth',2],['Lutnick','Lutnick',2],['Warsh','Warsh',3],['Powell','Jerome Powell|Fed(?:’s|\'s)? Powell',2],['Xi Jinping','Xi Jinping|Xi',3],['Putin','Putin',3],['Zelensky','Zelenskyy?|Zelenskiy',2],['Netanyahu','Netanyahu',1],['Eisenkot','Eisenkot',1],['Modi','Modi',2],['Lagarde','Lagarde',3],['Macron','Macron',2],['Merz','Merz',2],['Starmer','Starmer',2],['Carney','Carney',2],['Takaichi','Takaichi',2],['Lee Jae-myung','Lee Jae[- ]myung',2],['Erdogan','Erdo[gğ]an',1],['Mohammed bin Salman','Mohammed bin Salman|MBS',2],['Milei','Milei',1],['Lula','Lula',2],['Jensen Huang','Jensen Huang|Nvidia(?:’s|\'s)? Huang',1],['Altman','Sam Altman|Altman',1],['Dimon','Dimon',1],['Buffett','Buffett',1]].map(([name,re,reach])=>({name,re,reach}));
// Past forms that can also mean it was done to them, as in "Trump warned Cuba action illegal", are left out.
const verbs='says?|said|warns?|vows?|vowed|threatens?|announces?|announced|declares?|declared|claims?|orders?|demands?|urges?|calls? (?:for|on)|rules? out|signals?|tells?(?! troops)|hits? (?:back|out)|accuses?|denies|dismisses|rejects?|confirms?|backs?|agrees?|offers?|imposes?|signs?|posts?|posted|tweets?|pledges?|floats?|proposes?|suggests?|lashes out';
const said=people.map(p=>({...p,talks:new RegExp(`\\b(?:${p.re})\\b(?!['’]s)(?:,)?(?: [\\w-]+){0,2}? (?:${verbs})\\b|\\b(?:says?|said)\\b(?: [\\w-]+){0,2} (?:${p.re})$|: (?:${p.re})$`),any:new RegExp(`\\b(?:${p.re})\\b`)}));
// Trade, war, money and energy as people talk about them in a post, which is looser than how a headline is written.
const money=/\b(?:the Fed\b|federal reserve|interest rates?|rate cuts?|inflation|stock market|the dollar|recession|debt ceiling|tariffs?|trade (?:deal|war|deficit|talks)|sanctions?|export controls?|oil (?:prices?|exports?|production|reserves?)|gas(?:oline)? prices|OPEC|semiconductors?|chips? (?:exports?|makers?)|rare earths?|strategic petroleum)\b/i,power=/\b(?:war|deal|surrender\w*|talks|agreement|ceasefire|truce|attack\w*|bomb\w*|strikes?|military|trade|oil|peace|missiles?|nuclear|invasion|troops|blockade|embargo|strait|navy)\b/i;
const matters=t=>money.test(t)||named(t).some(x=>x.name!=='United States')&&power.test(t)||topical(t);
// The person takes a step instead of giving a view.
export const decided=t=>/\b(?:hereby|at my (?:direction|order)|on my orders?|effective (?:immediately|today|tomorrow|(?:on )?[A-Z][a-z]+ \d)|(?:I|we) (?:have|am|are|will be|just) (?:\w+ ){0,2}(?:sign(?:ed|ing)|direct(?:ed|ing)|order(?:ed|ing)|instruct(?:ed|ing)|authoriz(?:ed|ing)|impos(?:ed|ing)|paus(?:ed|ing)|lift(?:ed|ing)|agreed|appoint(?:ed|ing)|terminat(?:ed|ing))|(?<!\b(?:to|will|would|could|may|might|not) )(?:signs?|signed|orders?|ordered|imposes?|imposed|announces? (?:new |a )?(?:tariffs?|deal|ceasefire|sanctions?|ban)|lifts?|pauses?|fires?|agrees? to)\b(?! (?:could|may|might)))/i.test(t);
export function speaker(t){return said.find(p=>p.talks.test(t))}
const chatter=/\b(?:mortgage|bitcoin|crypto\w*|here'?s (?:how|why|what|where)|opinion|editorial|column|podcast|movie|film|football|golf|boxing|wedding|ballroom|stocks? to|price target|top pick|shares? (?:to|of)|explainer|quiz|poll finds|biography|girlfriend|wife|son|daughter)\b/i;
// A press headline that says what one of these people said about something that can move an economy.
export const voice=t=>!chatter.test(t)&&matters(t)?speaker(t)||null:null;
export function weighVoice(r){
 const t=r.title||'',p=people.find(p=>new RegExp('^(?:'+p.re+')\\b').test(t))||speaker(t)||{name:'A leader',reach:1},step=decided(t+' '+(r.remarks||'').slice(0,400)),post=r.role==='Leader posts',n=+(r.remarks||'').match(/^Reported by (\d+) outlets/)?.[1]||0;
 const said_=step&&post?t+' '+(r.remarks||'').slice(0,300):t,war=/\b(?:war|invasion|attack\w*|bomb\w*|missiles?|strikes?|troops|ceasefire|truce|surrender\w*|nuclear|blockade)\b/i.test(said_),cash=/\b(?:the Fed|federal reserve|interest rates?|rate cuts?|the dollar|inflation)\b/i.test(t),trade=/\b(?:tariffs?|sanctions?|export controls?|trade|embargo)\b/i.test(t),oil=/\b(?:oil|OPEC|hormuz|tankers?|pipelines?|gas prices|gasoline)\b/i.test(t),about=war?'security':cash?'interest rates and money':oil?'energy supply':trade?'trade rules':'';
 const score=[8,14,24,32][p.reach]+(war?20:cash||trade||oil?17:6)*(step?1.7:.8)+(oil&&war?6:0)+(post?8:n>=8?8:n>=4?5:2);
 // Talk alone is never Major. Only a step is.
 return {score:step&&!/^Early report/.test(r.remarks||'')?score:Math.min(66,score),why:(step?p.name+' announces a step':'A statement by '+p.name+', not a decision')+'.'+(about?' It touches '+about+'.':'')+(post?' Read from the post itself.':n?' Reported by '+n+' outlets.':'')};
}
const ent=s=>String(s||'').replace(/<!\[CDATA\[|\]\]>/g,'').replace(/<\/p>|<br\s*\/?>/gi,' ').replace(/<[^>]*>/g,'').replace(/&lt;/g,'<').replace(/&gt;/g,'>').replace(/<\/p>|<br\s*\/?>/gi,' ').replace(/<[^>]*>/g,'').replace(/&#0?39;|&rsquo;|&apos;/g,'’').replace(/&quot;|&ldquo;|&rdquo;/g,'"').replace(/&nbsp;|&#160;/g,' ').replace(/&amp;/g,'&').replace(/\s+/g,' ').trim();
const cut=(s,n)=>s.length<=n?s:s.slice(0,n).replace(/\s+\S*$/,'')+' …',link=/https?:\/\/\S+/g;
const personal=/\b(?:endorse\w*|my (?:complete|total) |ratings|fake news|new york times|washington post|late night|golf|merry christmas|happy (?:new year|birthday|thanksgiving)|rally|poll numbers?|book|museum|library)\b/i;
// One post becomes one short quote: the first sentence that is about the economy, trade, energy or war. Everything else is left out.
export function quoteFrom(name,text){
 const had=link.test(text);link.lastIndex=0;const t=text.replace(link,' ').replace(/\s+/g,' ').trim();if(t.length<25||/^RT\b/.test(t))return null;
 const parts=t.replace(/^(?:A )?STATEMENT (?:FROM|BY) THE PRESIDENT(?: OF THE UNITED STATES(?: OF AMERICA)?)?[:.,]?\s*/i,'').replace(/\b(U\.S|U\.K|Mr|Mrs|Dr|Gen|St|No|J|D\.C|[A-Z])\./g,'$1\u0001').split(/(?<=[.!?]["”’)]?)\s+/).map(s=>s.replace(/\u0001/g,'.').trim()).filter(Boolean);
 if(had&&parts.length===1&&!/[.!?]["”’)]?$/.test(t)&&!/\b(?:I|we|our|my)\b/i.test(t))return null; // A shared article with no words of their own.
 if(personal.test(parts[0]))return null;const i=parts.findIndex(s=>s.length>20&&matters(s));if(i<0)return null;
 const q=s=>s.replace(/["“”]/g,'’');return {title:name+': “'+q(cut(parts[i],150))+'”',summary:'The post says: “'+q(cut(parts.slice(i,i+3).join(' '),260))+'”'};
}
export function truths(xml){
 if(!/<rss\b/i.test(xml))throw Error('Post archive changed format');
 return [...xml.matchAll(/<item\b[^>]*>([\s\S]*?)<\/item>/gi)].flatMap(([,s])=>{const g=k=>s.match(new RegExp('<'+k+'(?: [^>]*)?>([\\s\\S]*?)</'+k+'>','i'))?.[1]||'',at=Date.parse(ent(g('pubDate'))),url=ent(g('link'));if(!at||!/^https?:/.test(url)||/repost/i.test(g('archive:postType'))||/true/i.test(g('archive:removed')))return [];const q=quoteFrom('Trump',ent(g('description')));return q?[{...q,url,at}]:[]});
}
export function bluesky(name){return json=>{const f=JSON.parse(json).feed;if(!Array.isArray(f))throw Error('Bluesky answer changed');return f.flatMap(({post,reason,reply})=>{const at=Date.parse(post?.record?.createdAt),id=post?.uri?.split('/').at(-1);if(reason||reply||!at||!id)return [];const q=quoteFrom(name,ent(post.record.text));return q?[{...q,url:'https://bsky.app/profile/'+post.author.handle+'/post/'+id,at}]:[]})}}
