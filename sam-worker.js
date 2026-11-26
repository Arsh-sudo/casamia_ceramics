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
  try { [e, d] = await Promise.all([raw('sam-encoder.onnx', 'sam-encoder0', 28157093), raw('sam-decoder.onnx', 'sam-decoder0', 16500272)]); }
  catch (err) {
    [e, d] = await Promise.all([
      model('sam-encoder', [0, 1], [18771461, 18771461]),
      model('sam-decoder', [0, 1], [11000248, 11000248])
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

async function decode(m) {
  if (!emb) throw new Error('No image encoded');
  const pts = m.points; const n = pts.length + 1;
  const coords = new Float32Array(n * 2), labels = new Float32Array(n);
  pts.forEach((p, i) => { coords[i * 2] = p[0]; coords[i * 2 + 1] = p[1]; labels[i] = p[2]; });
  labels[n - 1] = -1;
  const hasMask = m.maskInput ? 1 : 0;
  const feeds = {
    image_embeddings: emb,
    point_coords: new ort.Tensor('float32', coords, [1, n, 2]),
    point_labels: new ort.Tensor('float32', labels, [1, n]),
    mask_input: new ort.Tensor('float32', m.maskInput || new Float32Array(256 * 256), [1, 1, 256, 256]),
    has_mask_input: new ort.Tensor('float32', new Float32Array([hasMask]), [1]),
    orig_im_size: new ort.Tensor('float32', new Float32Array(size), [2])
  };
  const out = await dec.run(feeds);
  const mask = out.masks.data, low = out.low_res_masks.data;
  return { mask: new Float32Array(mask), low: new Float32Array(low), iou: out.iou_predictions.data[0], w: size[1], h: size[0] };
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
