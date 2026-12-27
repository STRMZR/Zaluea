// Builds hosted/land.mjs (light) and hosted/land-fine.mjs (sharp coasts, loaded when zoomed in) from Natural Earth 1:50m, which is public domain.
// Run by hand: node cloud/land.mjs <folder with the ne_50m_*.geojson files>. The watcher never runs this. AGPL-3.0-only.
import fs from 'node:fs';
const dir=process.argv[2],read=f=>JSON.parse(fs.readFileSync(dir+'/'+f+'.geojson','utf8')).features;
const xy=([lo,la])=>[(lo+180)/360*1000,(80-la)/360*1000];
function thin(p,tol){ // Douglas-Peucker
 const keep=new Uint8Array(p.length);keep[0]=keep[p.length-1]=1;const todo=[[0,p.length-1]];
 while(todo.length){const [a,b]=todo.pop(),[ax,ay]=p[a],dx=p[b][0]-ax,dy=p[b][1]-ay,l=dx*dx+dy*dy;let far=0,at=0;for(let i=a+1;i<b;i++){const t=l?Math.max(0,Math.min(1,((p[i][0]-ax)*dx+(p[i][1]-ay)*dy)/l)):0,d=Math.hypot(p[i][0]-ax-t*dx,p[i][1]-ay-t*dy);if(d>far){far=d;at=i}}if(far>tol){keep[at]=1;todo.push([a,at],[at,b])}}
 return p.filter((_,i)=>keep[i])}
const area=p=>Math.abs(p.reduce((s,[x,y],i)=>{const [u,v]=p[(i+1)%p.length];return s+x*v-u*y},0)/2);
const pack=(p,k)=>{let a=0,b=0;return p.map(([x,y])=>{const X=Math.round(x*k),Y=Math.round(y*k),r=[X-a,Y-b];a=X;b=Y;return r}).filter((r,i)=>!i||r[0]||r[1]).flat().join(' ')};
const rings=(fs_,tol,min,k)=>fs_.flatMap(f=>f.geometry.type==='Polygon'?[f.geometry.coordinates]:f.geometry.coordinates).flatMap(poly=>poly.map(r=>r.map(xy))).filter(r=>area(r)>=min).map(r=>{const half=r.length>>1,p=[...thin(r.slice(0,half+1),tol),...thin(r.slice(half),tol).slice(1)];return p.length>3?pack(p,k):''}).filter(Boolean);
const lines=(fs_,tol,k)=>fs_.flatMap(f=>f.geometry.type==='LineString'?[f.geometry.coordinates]:f.geometry.coordinates).map(l=>pack(thin(l.map(xy),tol),k));
const land=read('ne_50m_land'),lakes=read('ne_50m_lakes'),edge=read('ne_50m_admin_0_boundary_lines_land'),firm=edge.filter(f=>/^International/.test(f.properties.FEATURECLA)),open=edge.filter(f=>!firm.includes(f));
const make=(k,tol,min,lakeMin)=>({k,land:rings(land,tol,min,k),lakes:rings(lakes,tol,lakeMin,k),borders:lines(firm,tol,k),contested:lines(open,tol,k)});
const short={'Dem. Rep. Congo':'DR Congo','Central African Rep.':'Central African Rep.','United States of America':'United States','Dominican Rep.':'Dominican Rep.','S. Sudan':'South Sudan','W. Sahara':'Western Sahara','Bosnia and Herz.':'Bosnia','Eq. Guinea':'Eq. Guinea'},skip=/^(?:N\. Cyprus|Somaliland|Siachen|Baikonur|USNB|Dhekelia|Akrotiri|Antarctica|Ashmore|Indian Ocean Ter|Br\. Indian|Fr\. S\. Antarctic|Heard|S\. Geo)/;
const names=read('ne_50m_admin_0_countries').map(f=>f.properties).filter(p=>!skip.test(p.NAME)).map(p=>{const [x,y]=xy([p.LABEL_X,p.LABEL_Y]);return [short[p.NAME]||p.NAME,+x.toFixed(1),+y.toFixed(1),p.MIN_LABEL]}).sort((a,b)=>a[3]-b[3]);
const head='// Made by cloud/land.mjs from Natural Earth (public domain). Contested borders are kept apart so they can be drawn dashed.\n';
fs.writeFileSync('hosted/land.mjs',head+'export default '+JSON.stringify(make(10,.22,.6,2))+';\nexport const names='+JSON.stringify(names)+';\n');
fs.writeFileSync('hosted/land-fine.mjs',head+'export default '+JSON.stringify(make(50,.028,.004,.04))+';\n');
