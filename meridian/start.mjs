import {createServer} from 'node:http';
import {createDesk} from './service.mjs';
import {spawn} from 'node:child_process';
import {existsSync,readFileSync,statSync} from 'node:fs';
import {resolve,extname,sep} from 'node:path';
import {networkInterfaces} from 'node:os';
const phone=process.argv.includes('--phone');
const root=resolve('dist'),dashboard=existsSync(resolve(root,'dashboard.html'));
const desk=createDesk({dashboard,phone});
const server=createServer(async(req,res)=>{
 const p=new URL(req.url,'http://127.0.0.1').pathname;
 if(p==='/'){res.writeHead(302,{Location:'/desk/'});res.end();return}
 if(p.startsWith('/desk/'))return desk.handle(req,res);
 // The full dashboard stays on this computer. Phones reach /desk/ only, behind the pairing key.
 if(!/^(::1|(::ffff:)?127\.)/.test(req.socket.remoteAddress||'')||!/^(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$/.test(req.headers.host||'')){res.writeHead(403);res.end();return}
 const file=resolve(root,'.'+(p==='/dashboard'?'/dashboard.html':p));
 const types={'.html':'text/html','.js':'text/javascript','.mjs':'text/javascript','.css':'text/css','.json':'application/json','.geojson':'application/json','.png':'image/png','.svg':'image/svg+xml','.webp':'image/webp','.woff2':'font/woff2','.wasm':'application/wasm','.ico':'image/x-icon'};
 if(dashboard&&file.startsWith(root+sep)&&existsSync(file)&&statSync(file).isFile()){
  res.writeHead(200,{'Content-Type':types[extname(file)]||'application/octet-stream'});res.end(readFileSync(file));return;
 }
 res.writeHead(404);res.end();
});
server.listen(8787,phone?'0.0.0.0':'127.0.0.1',()=>{
 const link='http://127.0.0.1:8787/desk/';
 console.log('Meridian • '+link+' • Keep this window open. Ctrl+C stops collection.');
 if(phone)for(const a of Object.values(networkInterfaces()).flat().filter(a=>a.family==='IPv4'&&!a.internal))console.log('Phone • http://'+a.address+':8787/desk/pair?k='+desk.key+' • Keep this link private.');
 if(process.argv.includes('--open'))spawn('cmd.exe',['/c','start','',link],{stdio:'ignore'}).on('error',()=>{});
});
for(const sig of ['SIGINT','SIGTERM'])process.on(sig,()=>{desk.close();process.exit()});
