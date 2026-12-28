// The strike on Cuba of December 28, 2026 was filed as "a statement by Trump, not a decision". These keep that from happening again.
import test from 'node:test';
import assert from 'node:assert/strict';
import {assault} from './world.mjs';
import {apart,classify,stories} from './gdelt.mjs';
import {kept,owner,weigh} from './macro.mjs';
import {truths} from './voices.mjs';
import {locate} from './places.mjs';
test('a strike on another country is an event, whoever announces it',()=>{
 for(const t of ['Trump says US military launched strike against Cuba','US strikes Cuba LIVE updates: Trump warns of severe attack if Cuba retaliates','Why has the US struck Cuba and what do we know so far?','Russia strikes Ukraine as Christmas ceasefire ends','Israeli airstrikes hit Lebanon\'s eastern Bekaa Valley']){assert.ok(assault(t),t);assert.equal(classify(t),'Security coverage',t)}
 for(const t of ['Trump threatens \'much more powerful\' US attack if Cuba responds','US politicians warn Donald Trump against Cuba invasion','Lawmakers debate US strikes on Cuba','US strikes deal with China on chips','Dock workers strike hits Argentina exports','Congress would block a US strike on Cuba','Earthquake strikes Japan'])assert.ok(!assault(t),t);
});
test('a big strike is Major, on the map, and never merged into the threats before it',()=>{
 const w=weigh({title:'Trump says US military launched strike against Cuba',role:'Security coverage',outlets:6});assert.equal(w.level,'Major');assert.match(w.why,/Military strike/);
 assert.equal(locate({id:'a',role:'Security coverage',title:'Trump says US military launched strike against Cuba'}).place,'Cuba');
 assert.ok(apart('Trump says US military launched strike against Cuba','Trump claims Cuba has missiles, declines to discuss possible U.S. military action'));
 const bbc={role:'World news',title:'Why has the US struck Cuba and what do we know so far?'};assert.ok(kept(bbc));assert.equal(owner(bbc,''),'security');
});
test('a full day of security news does not hold back a Major story',()=>{
 const now=Date.parse('2026-12-28T08:20Z'),at=now-3e6,old=Array.from({length:6},(_,i)=>({title:['Russia strikes Ukraine','Israel strikes Lebanon','Iran strikes Iraq','Russia attacks Poland','Pakistan strikes Afghanistan','Turkey strikes Syria'][i]+' overnight, officials say',url:'https://x.com/'+i,at:now-9e6,role:'Security coverage',outlets:5,sites:[],count:5})),
 pool=['Trump says US launched strike against Cuba','Trump says US has launched strikes on Cuba\'s drone and missile program','US launches \'precision strike\' against Cuba, Trump says','Trump says US launched \'precision strike\' on Cuba, destroying Havana military facility & naval shipyard','Donald Trump says US military launched precision strike against Cuba, military facility and naval shipyard hit'].map((t,i)=>({t,d:'site'+i+'.com',u:'https://site'+i+'.com/a',at,role:'Security coverage'}));
 assert.ok(stories(pool,old,[],now).some(s=>/Cuba/.test(s.title)&&!s.early));
 assert.ok(stories([{...pool[0],d:'straitstimes.com'}],old,[],now).some(s=>/Cuba/.test(s.title)&&s.early));
});
test('a post that announces a strike is a step and has a place',()=>{
 const [p]=truths('<rss><item><pubDate>Mon, 28 Dec 2026 07:08:03 +0000</pubDate><link>https://www.trumpstruth.org/statuses/1</link><description>A STATEMENT FROM THE PRESIDENT OF THE UNITED STATES At my direction, the United States Military has launched a precision strike against Cuba to eliminate its drone program.</description></item></rss>');
 assert.match(p.title,/^Trump: “At my direction/);assert.equal(weigh({title:p.title,remarks:p.summary,role:'Leader posts'}).level,'Major');assert.equal(locate({id:'p',role:'Leader posts',title:p.title}).place,'Cuba');
});
