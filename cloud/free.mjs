// Free cloud path. The model can rank quotes but cannot generate facts or URLs.
import {unsupported} from '../meridian/track.mjs';
import {places} from '../meridian/reviewer.mjs';
import {eligible} from '../hosted/data.mjs';
const clean=x=>String(x||'').replace(/\s+/g,' ').trim();
function quotes(q){
 const details=clean(q.remarks).split(/(?<=[.!?])\s+/).filter(s=>s&&!/^(?:SEE (?:THE )?(?:DYNAMIC LIST|UPDATES)|FOR (?:MORE|FURTHER) INFORMATION|VISIT https?:)/i.test(s));
 // Keep qualifiers with their sentences. Never turn a reason into a standalone headline.
 const parts=[];
 for(const s of details){
  if(parts.length&&/^(?:implemented|due to|because|except|unless|however|this is|it is)\b/i.test(s))parts[parts.length-1]+=' '+s;
  else parts.push(s);
 }
 return [...new Set([...parts.filter(x=>x.length<=650),clean(q.title)])].filter(Boolean).slice(0,5);
}
export async function freeReview(q,past,model,spend=()=>{}){
 const important=q.priority>=2,at=Date.now(),own=quotes(q);
 const references=new Set([q.replaces].flat().filter(x=>typeof x==='string'));
 // Require an explicit document identifier in the source, never just common geography.
 const other=past.find(x=>x.track!==q.track&&references.has(x.id)&&eligible(x,at)&&at-x.releasedAt<864e5);
 let calls=0;
 async function rank(role,list,records){
  if(important&&model&&list.length>1){
   for(let i=0;i<2;i++){
    try{
     spend();
     const index=await model.select(role,list);
     const choice=list[index];
     if(Number.isInteger(index)&&choice&&!unsupported(choice,records,{places}).length){calls++;return choice}
    }catch{break}
   }
  }
  return list[0]||clean(q.title);
 }
 const focus=await rank('manager',own,[q]);
 const report=focus===clean(q.title)&&own.length>1?own[0]:focus;
 const result={...q,at,level:important?'important':'routine',report,related:[]};
 if(important){
  const options=[...new Set([report,...own,...(other?[other.report]:[])])];
  const lead=await rank('lead',options,other?[q,other]:[q]);
  result.brief=[...new Set([clean(q.title),lead,report])].join(' · ');
  if(other&&lead===other.report)result.related=[other.id];
  if(q.ends&&Number.isFinite(q.ends))result.talk=[{from:'lead',to:q.track,q:'When does '+clean(q.title).slice(0,130)+' end?',a:'Published end time: '+new Date(q.ends).toISOString(),at,done:Date.now(),url:q.url,ref:q.id}];
 }
 return {...result,by:calls?'qwen':'rules',mode:calls?'Extractive AI':'Source text',selections:calls};
}
