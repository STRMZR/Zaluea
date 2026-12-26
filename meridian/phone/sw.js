// Caches the app shell only. Observations are never cached here.
const shell=['./','app.js','style.css','icon-180.png','icon-192.png'];
self.addEventListener('install',e=>e.waitUntil(caches.open('meridian-1').then(c=>c.addAll(shell)).then(()=>self.skipWaiting())));
self.addEventListener('activate',e=>e.waitUntil(self.clients.claim()));
self.addEventListener('fetch',e=>{
 const u=new URL(e.request.url);if(e.request.method!=='GET'||!shell.some(s=>new URL(s,self.registration.scope).href===u.href))return;
 e.respondWith(fetch(e.request).then(r=>{if(r.ok){const c=r.clone();void caches.open('meridian-1').then(x=>x.put(e.request,c))}return r}).catch(()=>caches.match(e.request)));
});
