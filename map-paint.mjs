// Paints the world onto a sheet. Runs in a background thread where the browser allows it, so painting never holds up a drag. AGPL-3.0-only.
import base from './land.mjs?v=13';
const SOUTH=(80+89.5)/.36;
// Shapes arrive as small whole-number steps. Each becomes a path plus the box around it, so what is off the sheet is never drawn.
function shapes(rows,k,ring){return rows.map(r=>{const n=r.split(' '),p=new Path2D(),s=ring?new Path2D():p;let x=0,y=0,b=[1e9,1e9,-1e9,-1e9],px,py;for(let i=0;i<n.length;i+=2){x+=+n[i];y+=+n[i+1];const u=x/k,v=y/k;if(i)p.lineTo(u,v);else p.moveTo(u,v);
  // The date line and the south edge cut shapes apart. Those cuts are filled across, never outlined.
  if(ring){if(i&&!(u<.05&&px<.05||u>999.95&&px>999.95||v>SOUTH&&py>SOUTH))s.lineTo(u,v);else s.moveTo(u,v)}px=u;py=v;b=[Math.min(b[0],u),Math.min(b[1],v),Math.max(b[2],u),Math.max(b[3],v)]}if(ring)p.closePath();return {p,s,b}})}
const load=d=>({land:shapes(d.land,d.k,true),lakes:shapes(d.lakes,d.k,true),borders:shapes(d.borders,d.k),contested:shapes(d.contested,d.k)});
let light=null,fine=null,asked=null;
// x, y, W and H are the area in map units, s is sheet pixels per unit, r is sheet pixels per screen pixel.
export function paint(c,{x,y,W,H,s,r,C,sharp}){const g=c.getContext('2d',{alpha:false}),d=sharp&&fine?fine:light??=load(base);g.setTransform(1,0,0,1,0,0);g.fillStyle=C.water;g.fillRect(0,0,c.width,c.height);
 g.strokeStyle=C.grid;g.lineWidth=r;g.beginPath();const step=1000/24;for(let a=Math.ceil(x/step)*step;a<x+W;a+=step){g.moveTo((a-x)*s,0);g.lineTo((a-x)*s,c.height)}for(let la=-90;la<=90;la+=15){const v=((80-la)/.36-y)*s;g.moveTo(0,v);g.lineTo(c.width,v)}g.stroke();g.lineJoin='round';
 for(let n=Math.floor(x/1000);n<=Math.floor((x+W)/1000);n++){const o=n*1000,on=l=>l.filter(({b})=>b[2]+o>x&&b[0]+o<x+W&&b[3]>y&&b[1]<y+H),land=on(d.land),lakes=on(d.lakes);g.setTransform(s,0,0,s,(o-x)*s,-y*s);g.fillStyle=C.land;for(const q of land)g.fill(q.p);g.fillStyle=C.water;for(const q of lakes)g.fill(q.p);
  g.strokeStyle=C.coast;g.lineWidth=.8*r/s;for(const q of land)g.stroke(q.s);g.lineWidth=.5*r/s;for(const q of lakes)g.stroke(q.s);g.globalAlpha=.75;g.lineWidth=.6*r/s;for(const q of on(d.borders))g.stroke(q.p);g.setLineDash([3*r/s,2.5*r/s]);for(const q of on(d.contested))g.stroke(q.p);g.setLineDash([]);g.globalAlpha=1}}
export const sharpen=()=>asked??=import('./land-fine.mjs?v=13').then(m=>{fine=load(m.default)}).catch(()=>{asked=null});
if(typeof WorkerGlobalScope!=='undefined'&&self instanceof WorkerGlobalScope)self.onmessage=async({data:j})=>{if(j.sharp&&!fine)await sharpen();const c=new OffscreenCanvas(j.cw,j.ch);paint(c,j);const bitmap=c.transferToImageBitmap();postMessage({id:j.id,bitmap},[bitmap])};
