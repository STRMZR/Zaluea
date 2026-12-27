// Free web search shared by the agents and the chat: GDELT for news in the last three months, Wikipedia for background. No keys. AGPL-3.0-only.
const text=s=>String(s??'').replace(/<[^>]*>/g,'').replace(/\s+/g,' ').trim(),ok=u=>{try{return /^https?:$/.test(new URL(u).protocol)}catch{return false}};
const stamp=t=>new Date(t).toISOString().replace(/\D/g,'').slice(0,14),skip=new Set('about after again all and any are because been before being can cause could did does during for from getting has have how into its just know latest look me more most new news now over please search should show some tell than that the their them there these they this those today two under update was were what whats when where which while who why will with would you your web online internet find google happening happened'.split(' '));
export const terms=q=>[...new Set((text(q).toLowerCase().match(/[a-z0-9][a-z0-9'’-]{2,}/g)||[]).filter(w=>!skip.has(w)))].slice(0,5);
// from and to are times. Without them the last week is searched.
export function newsURL(query,{from,to,max=40}={}){return 'https://api.gdeltproject.org/api/v2/doc/doc?query='+encodeURIComponent(query+' sourcelang:english')+'&mode=artlist&format=json&sort=hybridrel&maxrecords='+max+(from?'&startdatetime='+stamp(from)+'&enddatetime='+stamp(to):'&timespan=1w')}
export function articles(body){
 if(!/^\s*\{/.test(body)){const e=Error(/limit requests/i.test(body)?'Asked to slow down':'Search refused: '+text(body).slice(0,90));throw e}
 let j;try{j=JSON.parse(body)}catch{j=JSON.parse(body.replace(/\\(?!["\\/bfnrtu])/g,'').replace(/[\u0000-\u001f]+/g,' '))}
 const seen=new Set();return (j.articles||[]).map(a=>({title:text(a.title).replace(/ ([,.:;!?%])/g,'$1').replace(/\s+[|–—-]\s+[^|–—-]{2,40}$/,''),url:a.url,domain:String(a.domain||'').replace(/^www\./,''),at:Date.parse(String(a.seendate||'').replace(/^(\d{4})(\d\d)(\d\d)T(\d\d)(\d\d)(\d\d)Z$/,'$1-$2-$3T$4:$5:$6Z'))})).filter(a=>a.title.length>15&&ok(a.url)&&Number.isFinite(a.at)).filter(a=>{const k=a.title.toLowerCase();return !seen.has(k)&&seen.add(k)});
}
const words=t=>new Set((t.toLowerCase().match(/[a-z]{4,}/g)||[]).map(w=>w.replace(/(?:ing|ed|es|s)$/,'')));
export function overlap(a,b){const x=words(a),y=words(b);let n=0;for(const w of x)if(y.has(w))n++;return {n,share:n/Math.max(1,Math.min(x.size,y.size))}}
// The app's own index: one file a day with headlines from the last nine days.
export async function ownNews(get,now=Date.now(),days=8){const base='https://raw.githubusercontent.com/STRMZR/Zaluea/data/news/',all=await Promise.all(Array.from({length:days},(_,i)=>new Date(now-i*864e5).toISOString().slice(0,10)).map(async d=>{try{const r=await get(base+d+'.json');return r.ok?await r.json():[]}catch{return []}}));return all.flat().filter(r=>Array.isArray(r)&&typeof r[0]==='string').map(([title,domain,url,at,copies])=>({title,domain:String(domain||''),url:ok(url)?url:'',at:at*6e4,copies:+copies||1}))}
// Best matches first: more of the words, then how many sites ran it, then newest. Near-identical headlines are shown once.
export function pick(rows,w,limit=6){const has=(t,x)=>new RegExp('(?:^|[^a-z0-9])'+x.replace(/[^a-z0-9]/g,'.').slice(0,Math.max(4,x.length-2)),'i').test(t),need=w.length>2?2:w.length,out=[];for(const r of rows.map(r=>({...r,n:w.filter(x=>has(r.title,x)).length})).filter(r=>r.n>=need&&r.url).sort((a,b)=>b.n-a.n||Math.min(b.copies,20)-Math.min(a.copies,20)||b.at-a.at)){if(!out.some(o=>overlap(o.title,r.title).share>=.7))out.push(r);if(out.length>=limit)break}return out}
// For the chat: what the web says about a question, or an honest account of why it could not look.
export async function lookup(q,get=u=>fetch(u,{signal:AbortSignal.timeout(25000)}),wait=ms=>new Promise(r=>setTimeout(r,ms))){
 const w=terms(q);if(!w.length)return {news:[],wiki:null,note:'Give me a few words to search for.'};
 const news=async()=>{for(let i=0;i<2;i++){try{const r=await get(newsURL(w.join(' '),{max:25})),b=await r.text();if(r.status!==429)return articles(b).filter(a=>w.filter(x=>a.title.toLowerCase().includes(x.slice(0,5))).length>=Math.min(2,w.length)).slice(0,5);}catch(e){if(i||!/slow down/.test(e.message))throw e}await wait(6500)}throw Error('Asked to slow down')};
 const wiki=async()=>{const r=await get('https://en.wikipedia.org/w/api.php?action=query&generator=search&gsrlimit=1&prop=extracts%7Cinfo&exintro=1&explaintext=1&exsentences=2&inprop=url&format=json&origin=*&gsrsearch='+encodeURIComponent(w.join(' ')));const p=Object.values((await r.json()).query?.pages||{})[0];return p?.extract&&w.some(x=>p.title.toLowerCase().includes(x.slice(0,5)))?{title:text(p.title),text:text(p.extract).slice(0,420),url:p.fullurl}:null};
 const own=async()=>pick(await ownNews(get),w),[o,b]=await Promise.allSettled([own(),wiki()]),mine=o.value||[];
 // The outside search is slow and often busy, so it is only asked when our own index has little.
 let more=[],note='';if(mine.length<2)try{more=await news()}catch{note=mine.length?'':'My news index has nothing on this, and the wider news search did not answer. Try again later.'}
 return {news:[...mine,...more.filter(a=>!mine.some(m=>overlap(m.title,a.title).share>=.7))].slice(0,6),wiki:b.value||null,note};
}
