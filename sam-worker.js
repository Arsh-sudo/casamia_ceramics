/* Segment-anything worker: runs the MobileSAM image encoder once per photo and
   the prompt decoder for every hover / click. Keeps the main thread smooth. */
'use strict';
const BASE = new URL('./', self.location.href).href;
try { importScripts(BASE + 'ort.wasm.min.js'); }
catch (e) { importScripts('https://cdn.jsdelivr.net/npm/onnxruntime-web@1.17.3/dist/ort.wasm.min.js'); }
ort.env.wasm.wasmPaths = BASE;
ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;

let enc = null, dec = null, emb = null, size = null;

async function fetchBytes(url, key, total) {
  const r = await fetch(url);
  if (!r.ok) throw new Error('Could not load ' + url + ' (' + r.status + ')');
  if (!r.body || !r.body.getReader) {
    const b = new Uint8Array(await r.arrayBuffer());
    postMessage({ type: 'progress', key, loaded: total, total });
    return b;
  }
  const reader = r.body.getReader();
  const chunks = []; let got = 0, last = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value); got += value.length;
    const now = performance.now();
    if (now - last > 120) { last = now; postMessage({ type: 'progress', key, loaded: Math.min(got, total), total }); }
  }
  postMessage({ type: 'progress', key, loaded: total, total });
  const out = new Uint8Array(got); let o = 0;
  for (const c of chunks) { out.set(c, o); o += c.length; }
  return out;
}

/* Model weights ship as base64 JSON chunks (the host serves no .onnx files
   and caps single files at 20 MB). */
async function fetchPart(name, key, total) {
  const bytes = await fetchBytes(BASE + 'models/' + name, key, total);
  const obj = JSON.parse(new TextDecoder().decode(bytes));
  const bin = atob(obj.b64), out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}
async function model(prefix, parts, sizes) {
  const chunks = await Promise.all(parts.map((p, i) => fetchPart(prefix + '-' + i + '.json', prefix + i, sizes[i])));
  const total = chunks.reduce((s, c) => s + c.length, 0), out = new Uint8Array(total); let o = 0;
  for (const c of chunks) { out.set(c, o); o += c.length; }
  return out;
}
async function init() {
  if (enc && dec) return;
  // Prefer plain .onnx files (normal web hosting); fall back to the JSON chunks.
  const raw = async (name, key, size) => { const r = await fetch(BASE + 'models/' + name, { method: 'HEAD' }); if (!r.ok) throw new Error('no raw'); return fetchBytes(BASE + 'models/' + name, key, size); };
  let e, d;
  try { [e, d] = await Promise.all([raw('sam-encoder.onnx', 'sam-encoder0', 28157093), raw('sam-decoder.onnx', 'sam-decoder0', 16500484)]); }
  catch (err) {
    [e, d] = await Promise.all([
      model('sam-encoder', [0, 1], [18771461, 18771461]),
      model('sam-decoder', [0, 1], [11000388, 11000388])
    ]);
  }
  const opt = { executionProviders: ['wasm'], graphOptimizationLevel: 'all' };
  enc = await ort.InferenceSession.create(e, opt);
  dec = await ort.InferenceSession.create(d, opt);
}

async function encode(m) {
  size = [m.h, m.w];
  const t = new ort.Tensor('float32', m.data, [m.h, m.w, 3]);
  const t0 = performance.now();
  const out = await enc.run({ input_image: t });
  emb = out.image_embeddings;
  return { ms: performance.now() - t0 };
}

/* SAM gives four candidate masks per prompt (part, object, whole...).
   Score each, pick a sensible default and send all four back so the page
   can let the user grow or shrink the selection. */
function upsample(all, k, w, h) {
  const out = new Float32Array(w * h), base = k * 65536, s = 256 / 1024;
  for (let y = 0; y < h; y++) {
    const v = Math.min(255, Math.max(0, (y + 0.5) * s - 0.5)), y0 = Math.floor(v), y1 = Math.min(255, y0 + 1), fy = v - y0;
    for (let x = 0; x < w; x++) {
      const u = Math.min(255, Math.max(0, (x + 0.5) * s - 0.5)), x0 = Math.floor(u), x1 = Math.min(255, x0 + 1), fx = u - x0;
      const a = all[base + y0 * 256 + x0], b = all[base + y0 * 256 + x1], c = all[base + y1 * 256 + x0], d = all[base + y1 * 256 + x1];
      out[y * w + x] = (a + (b - a) * fx) * (1 - fy) + (c + (d - c) * fx) * fy;
    }
  }
  return out;
}
function pickLevel(iou, stab, area) {
  let valid = [0, 1, 2, 3].filter((k) => stab[k] >= 0.8 && area[k] > 0.0005);
  if (!valid.length) valid = [[0, 1, 2, 3].reduce((p, k) => (iou[k] > iou[p] ? k : p), 0)];
  const mx = Math.max(...valid.map((k) => iou[k]));
  return valid.filter((k) => iou[k] >= mx - 0.06).reduce((p, k) => (area[k] > area[p] ? k : p));
}
async function decode(m) {
  if (!emb) throw new Error('No image encoded');
  const pts = m.points; const n = pts.length + 1;
  const coords = new Float32Array(n * 2), labels = new Float32Array(n);
  pts.forEach((p, i) => { coords[i * 2] = p[0]; coords[i * 2 + 1] = p[1]; labels[i] = p[2]; });
  labels[n - 1] = -1;
  const feeds = {
    image_embeddings: emb,
    point_coords: new ort.Tensor('float32', coords, [1, n, 2]),
    point_labels: new ort.Tensor('float32', labels, [1, n]),
    mask_input: new ort.Tensor('float32', new Float32Array(256 * 256), [1, 1, 256, 256]),
    has_mask_input: new ort.Tensor('float32', new Float32Array([0]), [1]),
    orig_im_size: new ort.Tensor('float32', new Float32Array([Math.max(8, Math.round(size[0] / 8)), Math.max(8, Math.round(size[1] / 8))]), [2])
  };
  const out = await dec.run(feeds);
  const all = new Float32Array(out.all_masks.data), iou = Array.from(out.all_iou.data);
  const h = size[0], w = size[1], ch = Math.ceil(256 * h / 1024), cw = Math.ceil(256 * w / 1024);
  const stab = [], area = [];
  for (let k = 0; k < 4; k++) {
    let hi = 0, lo = 0, pos = 0; const b = k * 65536;
    for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) { const v = all[b + y * 256 + x]; if (v > 1) hi++; if (v > -1) lo++; if (v > 0) pos++; }
    stab.push(lo ? hi / lo : 0); area.push(pos / (ch * cw));
  }
  const pick = pickLevel(iou, stab, area);
  const mask = upsample(all, pick, w, h);
  return { mask, low: all, iou, stab, area, pick, w, h };
}

self.onmessage = async (ev) => {
  const m = ev.data;
  try {
    if (m.type === 'init') { await init(); postMessage({ id: m.id, ok: true }); }
    else if (m.type === 'encode') { const r = await encode(m); postMessage({ id: m.id, ok: true, ...r }); }
    else if (m.type === 'decode') {
      const r = await decode(m);
      postMessage({ id: m.id, ok: true, ...r }, [r.mask.buffer, r.low.buffer]);
    }
  } catch (err) {
    postMessage({ id: m.id, ok: false, error: String(err && err.message || err) });
  }
};
