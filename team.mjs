// The team's real discussions and the AI trading desk. Everything shown here was written by the model and checked against its evidence. AGPL-3.0-only.
import {people,thoughts} from './data-thoughts.mjs?v=17';
export {thoughts};
import {ink} from './ink.mjs?v=17';
const el=(t,p={},...k)=>{const n=document.createElement(t);Object.assign(n,p);n.append(...k.flat().filter(x=>x!=null&&x!==false&&x!==''));return n};
export const crewOf={airspace:'air',shipping:'ships',energy:'oil',metals:'metals',food:'food',security:'security',policy:'policy',economy:'economy',industry:'industry',leaders:'leaders',hazards:'storms'};
const tone={established:'stated',likely:'likely',possible:'possible','no link found':'unlikely',unknown:'no-evidence'},cap=s=>s.charAt(0).toUpperCase()+s.slice(1);
export const statusTag=s=>el('span',{className:'tag '+(tone[s]||''),textContent:cap(s)});
const verb={ask:'asks',answer:'answers',challenge:'challenges',reply:'replies to'};
// One discussion: the question and conclusion up front, the whole exchange underneath in the order it happened.
export function discussion(t,{open=false,ago=()=>'',go=()=>null}={}){
 const d=el('details',{className:'talk',open},el('summary',{},el('div',{className:'q'},el('span',{className:'meta'},statusTag(t.status),el('time',{textContent:ago(t.at)})),el('b',{textContent:t.question}),el('p',{},...ink(t.conclusion)))),
  el('div',{className:'in'},...t.turns.map(x=>el('div',{className:'turn '+x.from+' '+x.kind},el('header',{},el('b',{textContent:people[x.from]}),el('span',{textContent:(verb[x.kind]||'to')+' '+people[x.to]}),x.confidence&&el('small',{textContent:x.confidence+' confidence'}),x.changed&&x.changed!=='no'&&el('small',{textContent:x.changed==='yes'?'changed its view':'partly changed its view'})),el('p',{},...ink(x.text)))),
   el('div',{className:'turn lead end'},el('header',{},el('b',{textContent:'Lead'}),el('span',{textContent:'concludes'})),el('p',{},...ink(t.conclusion)),t.effect&&el('p',{},el('b',{textContent:'What it touches: '}),...ink(t.effect)),t.watch&&el('p',{},el('b',{textContent:'Would change its mind: '}),...ink(t.watch))),
   t.used.length?el('div',{className:'basis'},el('h4',{textContent:'Evidence that decided it'}),...t.used.map(u=>{const f=go(u.id);return f?el('button',{className:'ref',onclick:f,textContent:u.title}):u.url?el('a',{className:'ref',href:u.url,target:'_blank',rel:'noopener noreferrer',textContent:u.title}):el('span',{className:'ref plain',textContent:u.title})})):null));
 d.dataset.at=t.at;return d;
}
