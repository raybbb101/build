// オフラインでも遊べるように、ゲーム本体・モデル・three.js を端末に保存する
const CACHE='hakoniwa-v6';
const T='https://cdn.jsdelivr.net/npm/three@0.170.0/';
const PRE=['./','index.html','manifest.webmanifest','icons/icon-192.png','icons/icon-512.png',
 ...['grass_ground','rock_boulder','rock_crag','rock_stones','bush','flowers','lake'].map(f=>`models/${f}.glb`),
 T+'build/three.module.js',T+'examples/jsm/controls/OrbitControls.js',T+'examples/jsm/loaders/GLTFLoader.js',
 T+'examples/jsm/utils/BufferGeometryUtils.js',T+'examples/jsm/objects/Sky.js'];
self.addEventListener('install',e=>e.waitUntil(caches.open(CACHE).then(c=>Promise.all(PRE.map(u=>c.add(u).catch(()=>{}))))));
self.addEventListener('activate',e=>e.waitUntil(caches.keys().then(ks=>Promise.all(ks.filter(k=>k!==CACHE).map(k=>caches.delete(k)))).then(()=>self.clients.claim())));
self.addEventListener('fetch',e=>{const r=e.request;if(r.method!=='GET')return;const u=new URL(r.url);
 const page=r.mode==='navigate'||u.pathname.endsWith('/index.html');
 if(page){ // 最新版を優先、オフラインなら保存版
  e.respondWith(fetch(r).then(res=>{const c=res.clone();caches.open(CACHE).then(k=>k.put('index.html',c));return res}).catch(()=>caches.match('index.html')));return}
 if(u.origin!==location.origin&&!/cdn\.jsdelivr\.net|fonts\.(googleapis|gstatic)\.com/.test(u.host))return;
 e.respondWith(caches.match(r).then(hit=>hit||fetch(r).then(res=>{if(res.ok||res.type==='opaque'){const c=res.clone();caches.open(CACHE).then(k=>k.put(r,c))}return res})))});
