#!/usr/bin/env node
/* Casamia Room Visualizer: static file server + phone-to-computer photo relay.
   Run:  node server.js            (port 8080, or PORT=3000 node server.js)
   No dependencies. Behind HTTPS in production (phones need it for the camera
   on some browsers, and the QR link uses whatever origin the page runs on).

   Relay API (used by app.js):
     GET  /api/relay/ping      -> "casamia-relay"
     POST /api/relay/CODE      body = JPEG/PNG (max 12 MB), kept 10 minutes
     GET  /api/relay/CODE      -> 200 image once (then deleted) or 204         */
const http = require('http');
const fs = require('fs');
const path = require('path');

const ROOT = __dirname;
const PORT = +process.env.PORT || 8080;
const MAX = 12 * 1024 * 1024, TTL = 10 * 60 * 1000;
const TYPES = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.json': 'application/json', '.css': 'text/css', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.png': 'image/png', '.svg': 'image/svg+xml', '.wasm': 'application/wasm', '.onnx': 'application/octet-stream', '.md': 'text/plain; charset=utf-8' };
const box = new Map(); // CODE -> { buf, type, t }

setInterval(() => { const now = Date.now(); for (const [k, v] of box) if (now - v.t > TTL) box.delete(k); }, 60000).unref();

function relay(req, res, code) {
  if (code === 'ping') { res.writeHead(200, { 'Content-Type': 'text/plain', 'Cache-Control': 'no-store' }); return res.end('casamia-relay'); }
  if (!/^[A-Z0-9]{4,8}$/.test(code)) { res.writeHead(400); return res.end(); }
  if (req.method === 'POST') {
    const type = String(req.headers['content-type'] || '');
    if (!/^image\/(jpeg|png|webp|heic|heif)/.test(type)) { res.writeHead(415); return res.end(); }
    const parts = []; let n = 0, dead = false;
    req.on('data', (c) => { n += c.length; if (n > MAX) { dead = true; res.writeHead(413); res.end(); req.destroy(); } else parts.push(c); });
    req.on('end', () => { if (dead) return; box.set(code, { buf: Buffer.concat(parts), type, t: Date.now() }); res.writeHead(204); res.end(); });
    return;
  }
  if (req.method === 'GET') {
    const v = box.get(code);
    if (!v) { res.writeHead(204, { 'Cache-Control': 'no-store' }); return res.end(); }
    box.delete(code);
    res.writeHead(200, { 'Content-Type': v.type, 'Cache-Control': 'no-store' }); return res.end(v.buf);
  }
  res.writeHead(405); res.end();
}

http.createServer((req, res) => {
  const url = new URL(req.url, 'http://x');
  const m = /^\/api\/relay\/([A-Za-z0-9]+)$/.exec(url.pathname);
  if (m) return relay(req, res, m[1] === 'ping' ? 'ping' : m[1].toUpperCase());
  let p = decodeURIComponent(url.pathname); if (p.endsWith('/')) p += 'index.html';
  const file = path.join(ROOT, path.normalize(p).replace(/^(\.\.[\/\\])+/, ''));
  if (!file.startsWith(ROOT) || /[\/\\]\./.test(p) || path.basename(file) === 'server.js') { res.writeHead(404); return res.end(); }
  fs.stat(file, (err, st) => {
    if (err || !st.isFile()) { res.writeHead(404); return res.end('Not found'); }
    res.writeHead(200, { 'Content-Type': TYPES[path.extname(file).toLowerCase()] || 'application/octet-stream', 'Content-Length': st.size });
    fs.createReadStream(file).pipe(res);
  });
}).listen(PORT, () => console.log(`Casamia Room Visualizer on http://localhost:${PORT}`));
