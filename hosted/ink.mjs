// Emphasis for everything the agents write. One meaning each, so it helps instead of shouting. AGPL-3.0-only.
// Bold: who, where, how much and how sure. Italic: quotes and doubts. Underline: dates and times.
const places="Afghanistan|Albania|Algeria|Argentina|Armenia|Australia|Austria|Azerbaijan|Bahrain|Bangladesh|Belarus|Belgium|Bolivia|Brazil|Britain|Bulgaria|Canada|Central African Republic|Chile|China|Colombia|Cuba|Czech Republic|Denmark|(?:DR|Democratic Republic of(?: the)?) Congo|Ecuador|Egypt|Estonia|Ethiopia|European Union|Finland|France|Georgia|Germany|Ghana|Greece|Guatemala|Hong Kong|Hungary|India|Indonesia|Iran|Iraq|Ireland|Israel|Italy|Japan|Jordan|Kazakhstan|Kenya|Kuwait|Latvia|Lebanon|Libya|Lithuania|Malaysia|Mexico|Moldova|Morocco|Myanmar|Netherlands|New Zealand|Niger|Nigeria|North Korea|Norway|Oman|Pakistan|Panama|Peru|Philippines|Poland|Portugal|Qatar|Romania|Russia|Saudi Arabia|Senegal|Serbia|Singapore|Slovakia|Somalia|South Africa|South Korea|Spain|Sri Lanka|Sudan|Sweden|Switzerland|Syria|Taiwan|Tanzania|Thailand|Tunisia|Turkey|Uganda|Ukraine|United Arab Emirates|United Kingdom|United States|Venezuela|Vietnam|Yemen|Zambia|Zimbabwe|Middle East|Florida|Colorado|Texas|New York|Red Sea|Strait of Hormuz|Suez Canal|Panama Canal|Black Sea";
const groups="NATO|OPEC\\+?|FAA|Federal Reserve|European Central Bank|Bank of (?:Japan|England|Canada)|Hezbollah|Hamas|Houthis?";
const month='(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)',time='\\d{1,2}:\\d\\d\\s?[AP]M(?: (?:PST|PDT|Pacific))?';
const rules=[
 ['em','“[^”]*”'],
 ['em',"(?:This is the lead's own conclusion|That is my own conclusion|The evidence is thin|Sharing a topic does not prove|Several outlets can still be repeating|This is one publisher's account|Headline only|The watcher has not read|I have only seen the headlines|Markets often ignore|The FAA does not say what they are|no source says it outright)[^.“”]*[.:]?"],
 ['u',`(?:(?:Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day, )?\\b${month} \\d{1,2}\\b(?:, \\d{4})?(?:(?:,| at) ${time})?|\\b${time}`],
 ['strong','(?<=^|[.:] )(?:Most likely|Probably not|Possibly|Likely|Unlikely|Yes|Not a coincidence|No good explanation yet|Major event|Significant event|Minor event)\\b'],
 ['strong','[+−-]?\\$?\\b\\d[\\d,]*(?:\\.\\d+)?(?:%| (?:hours?(?: \\d+ minutes?)?|minutes?|days|outlets|publishers|airports|reports|related reports?|of 100|million|billion|trillion)\\b)'],
 ['strong',`\\b(?:${places}|${groups})(?![\\w])`]];
const all=new RegExp(rules.map(r=>'('+r[1]+')').join('|'),'g'),most={strong:4,u:2,em:4};
// Splits a text into [style, words]. The same name is marked once, and each style has a limit per paragraph.
export function marks(text){
 const s=String(text??''),out=[],seen=new Set(),used={};let at=0;
 for(const m of s.matchAll(all)){const tag=rules[m.slice(1).findIndex(x=>x!=null)][0],key=m[0].toLowerCase();if(!m[0].trim()||seen.has(key)||(used[tag]||0)>=most[tag])continue;seen.add(key);used[tag]=(used[tag]||0)+1;if(m.index>at)out.push(['',s.slice(at,m.index)]);out.push([tag,m[0]]);at=m.index+m[0].length}
 if(at<s.length)out.push(['',s.slice(at)]);return out;
}
// Text only, never HTML, so nothing in a headline can run as code.
export const ink=text=>marks(text).map(([tag,t])=>{if(!tag)return t;const n=document.createElement(tag);n.textContent=t;return n});
