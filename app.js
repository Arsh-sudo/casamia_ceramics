(() => {
'use strict';
/* ===================================================================== core */
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const lerp = (a, b, t) => a + (b - a) * t;
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const nextFrame = () => new Promise((r) => requestAnimationFrame(() => r()));
const hex3 = (h) => { let x = h.slice(1); if (x.length === 3) x = x.split('').map((c) => c + c).join(''); const n = parseInt(x, 16); return [(n >> 16 & 255) / 255, (n >> 8 & 255) / 255, (n & 255) / 255]; };
const fmt = (n, d = 1) => n.toLocaleString('en-GB', { minimumFractionDigits: d, maximumFractionDigits: d });

/* ---- 3x3 matrices, row-major arrays of 9 ---- */
const M3 = {
  mul(a, b) {
    const r = new Array(9);
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) r[i * 3 + j] = a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j];
    return r;
  },
  inv(m) {
    const [a, b, c, d, e, f, g, h, i] = m;
    const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
    const det = a * A + b * B + c * C;
    if (Math.abs(det) < 1e-18) return null;
    const s = 1 / det;
    return [A * s, -(b * i - c * h) * s, (b * f - c * e) * s, B * s, (a * i - c * g) * s, -(a * f - c * d) * s, C * s, -(a * h - b * g) * s, (a * e - b * d) * s];
  },
  det(m) { const [a, b, c, d, e, f, g, h, i] = m; return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g); },
  ap(m, x, y) { const w = m[6] * x + m[7] * y + m[8]; return [(m[0] * x + m[1] * y + m[2]) / w, (m[3] * x + m[4] * y + m[5]) / w, w]; },
  vec(m, v) { return [m[0] * v[0] + m[1] * v[1] + m[2] * v[2], m[3] * v[0] + m[4] * v[1] + m[5] * v[2], m[6] * v[0] + m[7] * v[1] + m[8] * v[2]]; },
  T(m) { return [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]]; },
  cols(a, b, c) { return [a[0], b[0], c[0], a[1], b[1], c[1], a[2], b[2], c[2]]; },
  norm(m) { const s = m[8] !== 0 ? m[8] : 1; return m.map((v) => v / s); },
  scale(sx, sy) { return [sx, 0, 0, 0, sy, 0, 0, 0, 1]; }
};
const V3 = {
  cross: (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]],
  dot: (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
  len: (a) => Math.hypot(a[0], a[1], a[2]),
  norm: (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; },
  sub: (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]],
  add: (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
  mul: (a, s) => [a[0] * s, a[1] * s, a[2] * s]
};

/* Homography mapping 4 src points to 4 dst points (DLT, 8x8 solve). */
function homography(src, dst) {
  const A = [], bb = [];
  for (let k = 0; k < 4; k++) {
    const [x, y] = src[k], [u, v] = dst[k];
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]); bb.push(u);
    A.push([0, 0, 0, x, y, 1, -v * x, -v * y]); bb.push(v);
  }
  const n = 8;
  for (let c = 0; c < n; c++) {
    let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
    [A[c], A[p]] = [A[p], A[c]]; [bb[c], bb[p]] = [bb[p], bb[c]];
    const d = A[c][c]; if (Math.abs(d) < 1e-12) return null;
    for (let r = 0; r < n; r++) if (r !== c) {
      const f = A[r][c] / d; if (!f) continue;
      for (let k = c; k < n; k++) A[r][k] -= f * A[c][k];
      bb[r] -= f * bb[c];
    }
  }
  const h = bb.map((v, i) => v / A[i][i]);
  return [h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1];
}

/* Symmetric 3x3 eigen decomposition (Jacobi). Returns {vals, vecs(cols)} */
function eig3(S) {
  const a = [[S[0], S[1], S[2]], [S[3], S[4], S[5]], [S[6], S[7], S[8]]];
  const v = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  for (let sweep = 0; sweep < 30; sweep++) {
    let off = Math.abs(a[0][1]) + Math.abs(a[0][2]) + Math.abs(a[1][2]);
    if (off < 1e-14) break;
    for (const [p, q] of [[0, 1], [0, 2], [1, 2]]) {
      if (Math.abs(a[p][q]) < 1e-18) continue;
      const th = (a[q][q] - a[p][p]) / (2 * a[p][q]);
      const t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1));
      const c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let k = 0; k < 3; k++) { const akp = a[k][p], akq = a[k][q]; a[k][p] = c * akp - s * akq; a[k][q] = s * akp + c * akq; }
      for (let k = 0; k < 3; k++) { const apk = a[p][k], aqk = a[q][k]; a[p][k] = c * apk - s * aqk; a[q][k] = s * apk + c * aqk; }
      for (let k = 0; k < 3; k++) { const vkp = v[k][p], vkq = v[k][q]; v[k][p] = c * vkp - s * vkq; v[k][q] = s * vkp + c * vkq; }
    }
  }
  return { vals: [a[0][0], a[1][1], a[2][2]], vec: (i) => [v[0][i], v[1][i], v[2][i]] };
}

/* ============================================================== catalogue
   Products from Nabina Ceramic (nabinaceramic.com, Qatar), used until the
   client's own feed is connected. The first five carry the SKU and price
   shown in Nabina's online visualizer; the rest are representative items
   from the brands and ranges Nabina lists (no SKU or price is invented for
   them: they show "Price on request"). Textures are procedural stand-ins;
   when the live feed is connected each product's `image` replaces them.
   tex.t: 0 marble 1 travertine 2 concrete 3 wood 4 terrazzo 5 stone relief
          6 glaze 7 hex mosaic 8 fluted 9 speckle 10 wallpaper (seamless)   */
/* Departments. The MVP is tiles only; the others are set up (catalogue field,
   menu, tracking) and switched on here when their products are ready.
   surfaces: what each department can be placed on in a room photo.        */
const DEPARTMENTS = [
  { id: 'tiles', name: 'Tiles', on: true, surfaces: ['floor', 'wall'] },
  { id: 'sanitary', name: 'Sanitary ware', on: false, surfaces: [] },
  { id: 'furniture', name: 'Furniture & lighting', on: false, surfaces: [] },
  { id: 'kitchen', name: 'Kitchens & worktops', on: false, surfaces: ['counter'] }
];
const deptOn = (id) => !!(DEPARTMENTS.find((d) => d.id === id) || {}).on;
const CATS = [['floor', 'Floor tiles'], ['wall', 'Wall tiles'], ['counter', 'Countertops']];
const NB = { tiles: 'https://nabinaceramic.com/en/c/tiles', slab: 'https://nabinaceramic.com/en/c/slab', brands: 'https://nabinaceramic.com/en/brands' };
const COLORS = [['White', '#f2f0ec'], ['Ivory', '#ece3cf'], ['Beige', '#d9c6a6'], ['Grey', '#9a9a98'], ['Brown', '#8a6446'], ['Black', '#2a2a2c'], ['Green', '#2f6f73']];
const MARBLE = (c, p, q) => ({ t: 0, c, p, q });
const PRODUCTS = [
  // ---- as listed in Nabina's visualizer (SKU + price per m²)
  { id: 'mar280', brand: 'Marazzi', name: 'Marazzi 3D Wall Teal', sku: 'MAR280', price: 164.98, country: 'Italy', material: 'Ceramic', finish: 'Glossy', size: [30, 60], sizeKnown: false, color: 'Green', use: ['wall'], look: 'decor', url: NB.tiles,
    tex: { t: 5, c: ['#2f6f73', '#245b5f', '#4a8f91', '#1b4447'], p: [3, 1.4, 6, 0] } },
  { id: 'bruae543', brand: 'RAK Ceramics', name: 'RAK BRUAE543', sku: 'BRUAE543', price: 50.01, country: 'UAE', material: 'Porcelain', finish: 'Matt', size: [60, 60], sizeKnown: false, color: 'Beige', use: ['floor', 'wall'], url: NB.tiles,
    tex: { t: 9, c: ['#d8ccb6', '#cbbda4', '#e6ddcc', '#b3a58b'], p: [0.5, 1, 2.5, 0] } },
  { id: 'rocf1q0b54011', brand: 'Roca Tiles', name: 'Roca ROCF1Q0B54011', sku: 'ROCF1Q0B54011', price: 166.0, country: 'Spain', material: 'Porcelain', finish: 'Matt', size: [60, 120], sizeKnown: false, color: 'Grey', use: ['floor', 'wall'], url: NB.tiles,
    tex: { t: 2, c: ['#9c9a96', '#8a8884', '#b3b1ac', '#000'], p: [3.5, 0.9, 0.7, 1] } },
  { id: 'bcwl710', brand: 'Saloni', name: 'Saloni BCWL710', sku: 'BCWL710', price: 251.0, country: 'Spain', material: 'Ceramic', finish: 'Glossy', size: [30, 90], sizeKnown: false, color: 'White', use: ['wall'], url: NB.tiles,
    tex: MARBLE(['#f3f2ef', '#e8e7e3', '#8d8e92', '#b8b9bc'], [1.5, 2.4, 0, 0.9], [0.2, 0.4, 0.02, 0.7]) },
  { id: 'por007', brand: 'Porcelanosa', name: 'Vendome', collection: 'Vendome', sku: 'POR007', price: 411.0, country: 'Spain', material: 'Porcelain', finish: 'Polished', size: [120, 270], sizeKnown: true, color: 'Ivory', use: ['floor', 'wall', 'counter'], slab: 400, url: NB.slab,
    tex: MARBLE(['#efe7da', '#e6dccb', '#a89478', '#c9b393'], [1.4, 2.2, 0, 0.8], [0.7, 0.5, 0.026, 0.8]) },
  // ---- quartz worktops (Compac, Spain)
  { id: 'compac-unique-calacatta', dept: 'kitchen', brand: 'Compac', name: 'Unique Calacatta', collection: 'Unique', country: 'Spain', material: 'Quartz', finish: 'Polished', size: [154, 328], sizeKnown: false, color: 'White', use: ['counter', 'wall'], slab: 480, url: NB.slab,
    tex: MARBLE(['#f5f4f1', '#eceae5', '#6f6c69', '#a39a8c'], [1.1, 1.6, 0, 0.6], [0.6, 0.35, 0.032, 0.9]) },
  { id: 'compac-absolute-blanc', dept: 'kitchen', brand: 'Compac', name: 'Absolute Blanc', collection: 'Absolute', country: 'Spain', material: 'Quartz', finish: 'Polished', size: [154, 328], sizeKnown: false, color: 'White', use: ['counter', 'wall'], slab: 480, url: NB.slab,
    tex: { t: 9, c: ['#f4f4f2', '#ecebe8', '#fbfbfa', '#dcdad6'], p: [0.25, 1, 1.5, 0] } },
  { id: 'compac-absolute-noir', dept: 'kitchen', brand: 'Compac', name: 'Absolute Noir', collection: 'Absolute', country: 'Spain', material: 'Quartz', finish: 'Polished', size: [154, 328], sizeKnown: false, color: 'Black', use: ['counter', 'wall'], slab: 480, url: NB.slab,
    tex: { t: 9, c: ['#1e1f21', '#18191b', '#2b2c2f', '#3a3b3e'], p: [0.3, 1, 1.5, 0] } },
  // ---- Marazzi ranges
  { id: 'marazzi-gml-calacatta', brand: 'Marazzi', name: 'Grande Marble Look Calacatta', collection: 'Grande Marble Look', country: 'Italy', material: 'Porcelain', finish: 'Polished', size: [120, 240], sizeKnown: true, color: 'White', use: ['floor', 'wall', 'counter'], slab: 380, url: NB.slab,
    tex: MARBLE(['#f4f2ee', '#ebe8e2', '#6f6b67', '#b59c74'], [1.1, 1.6, 0, 0.6], [0.6, 0.35, 0.03, 0.9]) },
  { id: 'marazzi-gml-statuario', brand: 'Marazzi', name: 'Grande Marble Look Statuario', collection: 'Grande Marble Look', country: 'Italy', material: 'Porcelain', finish: 'Polished', size: [120, 240], sizeKnown: true, color: 'White', use: ['floor', 'wall', 'counter'], slab: 380, url: NB.slab,
    tex: MARBLE(['#f2f2f1', '#e6e6e5', '#5f6064', '#9a9ca1'], [1.5, 2.4, 0, 0.9], [0.2, 0.4, 0.024, 0.85]) },
  { id: 'marazzi-treverk-oak', brand: 'Marazzi', name: 'Treverk Oak', collection: 'Treverk', country: 'Italy', material: 'Porcelain', finish: 'Matt', size: [20, 120], sizeKnown: false, color: 'Beige', use: ['floor'], look: 'parquet', pat: 2, grout: 0.1, groutColor: '#8c7356', url: NB.tiles,
    tex: { t: 3, c: ['#c9a77f', '#ab8659', '#7f5b3a', '#000'], p: [14, 0.8, 0.5, 0] } },
  // ---- Nabina range, by material (sizes and finishes from Nabina's filters)
  { id: 'nb-concrete-grey', brand: 'Nabina range', name: 'Concrete Grey', collection: 'Concrete', country: '', material: 'Concrete-look porcelain', finish: 'Matt', size: [60, 120], sizeKnown: true, color: 'Grey', use: ['floor', 'wall'], url: NB.tiles,
    tex: { t: 2, c: ['#a3a19d', '#918f8b', '#b9b7b2', '#000'], p: [3.0, 0.8, 0.6, 1] } },
  { id: 'nb-travertine', brand: 'Nabina range', name: 'Travertine Beige', collection: 'Stone', country: '', material: 'Porcelain', finish: 'Matt', size: [60, 120], sizeKnown: true, color: 'Beige', use: ['floor', 'wall'], url: NB.tiles,
    tex: { t: 1, c: ['#d9c7a8', '#c8b08a', '#a08766', '#e6d8bf'], p: [1, 0.9, 1.2, 0.8] } },
  { id: 'nb-marble-brown', brand: 'Nabina range', name: 'Emperador Brown', collection: 'Marble', country: '', material: 'Porcelain', finish: 'Polished', size: [120, 120], sizeKnown: true, color: 'Brown', use: ['floor', 'wall'], url: NB.tiles,
    tex: MARBLE(['#5a3f2e', '#6c4e39', '#d9c4a6', '#8a6a4e'], [1.7, 2.6, 0, 1.0], [0.5, 0.6, 0.026, 0.8]) },
  { id: 'nb-terrazzo', brand: 'Nabina range', name: 'Terrazzo Grey', collection: 'Terrazzo', country: '', material: 'Porcelain', finish: 'Lappato', size: [60, 60], sizeKnown: true, color: 'Grey', use: ['floor', 'wall'], url: NB.tiles,
    tex: { t: 4, c: ['#cfccc7', '#6f6e6c', '#efeeea', '#a79f94'], p: [70, 0.75, 0.9, 1] } },
  { id: 'nb-ivory-silk', brand: 'Nabina range', name: 'Ivory Silk', collection: 'Marble', country: '', material: 'Ceramic', finish: 'Silk', size: [40, 80], sizeKnown: true, color: 'Ivory', use: ['wall'], url: NB.tiles,
    tex: MARBLE(['#ece3d0', '#e1d5bb', '#b9a688', '#f3ecde'], [1.8, 3.4, 0, 1.0], [0.4, 0.9, 0.018, 0.45]) },
  { id: 'nb-white-gloss-20', brand: 'Nabina range', name: 'White Gloss Square', collection: 'Ceramic', country: '', material: 'Ceramic', finish: 'Glossy', size: [20, 20], sizeKnown: true, color: 'White', use: ['wall', 'floor'], groutColor: '#cfccc6', url: NB.tiles,
    tex: { t: 6, c: ['#efeeeb', '#e6e4e0', '#f6f5f2', '#000'], p: [0.3, 2, 0.2, 0] } },
  { id: 'nb-hex-mosaic', brand: 'Nabina range', name: 'Carrara Hex Mosaic', collection: 'Mosaics', country: '', material: 'Mosaic', finish: 'Polished', size: [30, 30], sizeKnown: true, color: 'White', use: ['floor', 'wall'], cont: true, grout: 0, look: 'decor', url: NB.tiles,
    tex: { t: 7, c: ['#efeeeb', '#d9d8d5', '#a9a8a6', '#b9b6b0'], p: [48, 0.07, 0, 0] } },
  { id: 'nb-fluted-ivory', brand: 'Nabina range', name: 'Fluted Ivory', collection: 'Decor', country: '', material: 'Porcelain', finish: 'Matt', size: [40, 120], sizeKnown: true, color: 'Ivory', use: ['wall'], portrait: true, groutColor: '#d8cfbd', grout: 0.15, look: 'decor', url: NB.tiles,
    tex: { t: 8, c: ['#e9e0cd', '#ddd2bb', '#f2ebdd', '#000'], p: [80, 1, 0, 0] } },
  { id: 'nb-sage-glaze', brand: 'Nabina range', name: 'Sage Glaze', collection: 'Decor', country: '', material: 'Ceramic', finish: 'Glossy', size: [30, 30], sizeKnown: true, color: 'Green', use: ['wall'], groutColor: '#d9ddd3', grout: 0.15, look: 'decor', url: NB.tiles,
    tex: { t: 6, c: ['#a9b5a2', '#93a28c', '#c3ccbc', '#000'], p: [0.9, 9, 0.2, 0] } },
  { id: 'nb-outdoor-slate', brand: 'Nabina range', name: 'Outdoor Slate', collection: 'Outdoor', country: '', material: 'Porcelain', finish: 'Matt', size: [60, 60], sizeKnown: true, color: 'Grey', use: ['floor'], out: true, grout: 0.4, groutColor: '#5c5c5c', url: NB.tiles,
    tex: { t: 5, c: ['#4b4d50', '#3a3b3e', '#5f6164', '#2e2f31'], p: [3, 1.4, 6, 0] } },
  { id: 'nb-slab-nero', brand: 'Nabina range', name: 'Nero Marquina Slab', collection: 'Slab', country: '', material: 'Porcelain slab', finish: 'Polished', size: [154, 328], sizeKnown: true, color: 'Black', use: ['floor', 'wall', 'counter'], slab: 480, url: NB.slab,
    tex: MARBLE(['#1b1c1f', '#242528', '#e8e6e1', '#57565a'], [1.2, 1.8, 0, 0.9], [0.7, 0.4, 0.016, 0.95]) },
  { id: 'nb-slab-calacatta-gold', brand: 'Nabina range', name: 'Calacatta Gold Slab', collection: 'Slab', country: '', material: 'Porcelain slab', finish: 'Lappato', size: [154, 328], sizeKnown: true, color: 'White', use: ['floor', 'wall', 'counter'], slab: 480, url: NB.slab,
    tex: MARBLE(['#f5f2eb', '#ede7dc', '#857868', '#c29f62'], [1.3, 1.3, 0, 0.5], [0.9, 0.35, 0.036, 0.9]) }
];
PRODUCTS.forEach((p) => {
  p.dept = p.dept || 'tiles';
  p.look = p.look || 'tile';
  p.slab = p.slab || Math.max(240, Math.ceil(Math.max(...p.size) * 1.6));
  p.gloss = { Polished: 0.85, Glossy: 0.8, Lappato: 0.5, Honed: 0.22, Silk: 0.3, Satin: 0.3, Oiled: 0.08, Matt: 0.05 }[p.finish] ?? 0.1;
  p.sizeLabel = p.size[0] + '×' + p.size[1] + ' cm';
  p.priceLabel = p.price != null ? 'QAR ' + p.price.toFixed(2) + ' / m²' : 'Price on request';
});
const FINISHES = [...new Set(PRODUCTS.map((p) => p.finish))];
const MATERIALS = [...new Set(PRODUCTS.map((p) => p.material))];
const BRANDS = [...new Set(PRODUCTS.map((p) => p.brand))];
const byId = (id) => PRODUCTS.find((p) => p.id === id);
/* ============================================================ WebGL renderer */
const GLSL_NOISE = `
float h12(vec2 x){ vec3 r=fract(vec3(x.xyx)*vec3(.1031,.1030,.0973)); r+=dot(r,r.yzx+33.33); return fract((r.x+r.y)*r.z); }
vec2 h22(vec2 x){ vec3 r=fract(vec3(x.xyx)*vec3(.1031,.1030,.0973)); r+=dot(r,r.yzx+33.33); return fract((r.xx+r.yz)*r.zy); }
`;
const VS = `#version 300 es
in vec2 a; out vec2 vUv;
void main(){ vUv=a*.5+.5; gl_Position=vec4(a,0.,1.); }`;

const FS_BASE = `#version 300 es
precision highp float; in vec2 vUv; out vec4 o; uniform sampler2D uPhoto;
void main(){ o=vec4(texture(uPhoto,vec2(vUv.x,1.-vUv.y)).rgb,1.); }`;

const FS_BAKE = `#version 300 es
precision highp float; in vec2 vUv; out vec4 o;
uniform int uT; uniform vec3 c0,c1,c2,c3; uniform vec4 p,q,uReg; uniform float uSeed;
${GLSL_NOISE}
float gn(vec2 x){ vec2 i=floor(x),f=fract(x); vec2 u=f*f*f*(f*(f*6.-15.)+10.);
  vec2 ga=h22(i+uSeed)*2.-1., gb=h22(i+vec2(1,0)+uSeed)*2.-1., gc=h22(i+vec2(0,1)+uSeed)*2.-1., gd=h22(i+vec2(1,1)+uSeed)*2.-1.;
  return mix(mix(dot(ga,f),dot(gb,f-vec2(1,0)),u.x),mix(dot(gc,f-vec2(0,1)),dot(gd,f-vec2(1,1)),u.x),u.y)*.75+.5; }
float fbm(vec2 x,int oc){ float s=0.,a=.5,n=0.; mat2 R=mat2(.8,.6,-.6,.8); for(int i=0;i<8;i++){ if(i>=oc)break; s+=a*gn(x); n+=a; x=R*x*2.03+vec2(1.7,9.2); a*=.5; } return s/n; }
mat2 rot(float a){ return mat2(cos(a),sin(a),-sin(a),cos(a)); }

vec3 marble(vec2 u){
  vec2 x=rot(q.x)*(u-.5)*p.y*vec2(1.,.6);
  vec2 w1=vec2(fbm(x*.7+3.1,4),fbm(x*.7+7.7,4));
  vec2 xw=x+(w1-.5)*p.x*3.;
  float e=.003;
  float f=fbm(xw*.6,3), gx=fbm((xw+vec2(e,0.))*.6,3)-f, gy=fbm((xw+vec2(0.,e))*.6,3)-f;
  float d=abs(f-.5)/(length(vec2(gx,gy))/e+1e-3);
  float wid=q.z*(.25+1.5*smoothstep(.25,.8,gn(xw*1.8+9.))); float op=.35+.65*smoothstep(.3,.65,gn(xw*1.2+3.));
  float vein=(1.-smoothstep(wid*.3,wid,d))*op, soft=(1.-smoothstep(0.,wid*2.5,d))*op;
  float f2=fbm(xw*.9+21.,3), hx=fbm((xw+vec2(e,0.))*.9+21.,3)-f2, hy=fbm((xw+vec2(0.,e))*.9+21.,3)-f2;
  float d2=abs(f2-.5)/(length(vec2(hx,hy))/e+1e-3); float vein2=(1.-smoothstep(wid*.15,wid*.55,d2))*p.w;
  float sec=pow(1.-abs(2.*fbm(xw*1.7+5.,4)-1.),36.)*p.w;
  float fine=pow(1.-abs(2.*fbm(xw*4.2+17.,3)-1.),70.)*p.w;
  float cl=fbm((u-.5)*2.5+40.,4);
  vec3 col=mix(c0,c1,smoothstep(.3,.7,cl)*q.y);
  col=mix(col,c3,soft*.12);
  col=mix(col,mix(c2,c3,.45),soft*.1*q.w);
  col=mix(col,c2,vein*q.w);
  col=mix(col,mix(c2,c3,.3),vein2*.75*q.w);
  col=mix(col,c2,sec*.6*q.w);
  col=mix(col,c2,fine*.45*q.w);
  return col*(.99+.02*gn(u*900.));
}
vec3 travertine(vec2 u){
  vec2 x=(u-.5)*4.;
  float b=fbm(vec2(x.x*.6,x.y*9.)*p.x+fbm(x*2.,3)*p.z,5);
  vec3 col=mix(c0,c1,smoothstep(.36,.64,b)*p.w);
  col=mix(col,c3,smoothstep(.55,.7,fbm(vec2(x.x*1.2,x.y*40.)*p.x+5.,4))*.5);
  float pn=gn(vec2(x.x*14.,x.y*70.)*p.x);
  col=mix(col,c2,smoothstep(.8-p.y*.06,.86-p.y*.06,pn)*.8);
  return col*(.97+.06*gn(u*600.));
}
vec3 concrete(vec2 u){
  vec2 x=(u-.5)*p.x; float a=fbm(x,6), b=fbm(x*5.+9.,5), c=fbm(x*.4+3.,3);
  vec3 col=mix(c0,c1,smoothstep(.35,.7,a)*p.y); col=mix(col,c2,smoothstep(.55,.75,b)*p.y*.6); col*=.95+.1*c;
  col*=1.-step(1.-p.z*.004,h12(floor(u*1400.)+uSeed))*.45;
  return col*(.96+.08*gn(u*1200.)*p.w);
}
vec3 wood(vec2 u){
  float warp=fbm(vec2(u.x*1.1,u.y*5.),5);
  float y=u.y*p.x+(warp-.5)*p.y*7.;
  float ring=fract(y), band=smoothstep(0.,.55,ring)*smoothstep(1.,.62,ring);
  vec3 col=mix(c1,c0,.45+.55*band);
  float g1=gn(vec2(u.x*2.5,u.y*240.)), g2=gn(vec2(u.x*7.,u.y*820.));
  col*=.9+.13*g1+.07*g2;
  col=mix(col,c2,smoothstep(.62,.95,gn(vec2(u.x*1.6,u.y*p.x*4.)))*p.z*.55);
  col*=.94+.08*fbm(vec2(u.x*.8,u.y*2.)+30.,3);
  vec2 kc=vec2(u.x*2.5,u.y*10.), ki=floor(kc), kf=fract(kc)-.5;
  if(h12(ki+uSeed)>.95){ float dd=length(kf*vec2(1.,2.4)); col=mix(col,c2*.7,smoothstep(.24,.02,dd)*.8); }
  return col;
}
vec3 terrazzo(vec2 u){
  vec3 col=c0*(.97+.05*fbm(u*30.,3));
  for(int L=0;L<2;L++){
    vec2 x=u*p.x*(L==0?1.:3.2); vec2 i=floor(x), f=fract(x);
    for(int j=-1;j<=1;j++) for(int k=-1;k<=1;k++){
      vec2 g=vec2(j,k), id=i+g+float(L)*91.;
      if(h12(id+5.3)>p.y) continue;
      vec2 d=g+h22(id+uSeed*.3)-f; float r=(.16+.3*h12(id+1.7))*p.z*(L==0?1.:.7);
      vec2 dd=rot(h12(id+8.1)*6.28)*d*vec2(1.,1.+h12(id+2.2)*.8);
      float sh=length(dd)+(gn(dd*7.+id)-.5)*.16;
      if(sh<r){ float s=h12(id+3.3); vec3 cc=s<.45?c1:(s<.8?c2:c3); col=cc*(.88+.22*h12(id+4.4)); }
    }
  }
  return col;
}
vec3 relief(vec2 u){
  vec2 x=(u-.5)*p.x, xs=x*vec2(1.,1.+p.w*8.);
  float e=.004, h=fbm(xs,6), hx=fbm(xs+vec2(e,0),6)-h, hy=fbm(xs+vec2(0,e),6)-h;
  vec3 nn=normalize(vec3(-hx/e*p.y*.06,-hy/e*p.y*.06,1.)); float lam=dot(nn,normalize(vec3(-.4,.5,.75)));
  vec3 col=mix(c0,c1,smoothstep(.35,.65,fbm(vec2(x.x*.5,x.y*p.z)+3.,4)));
  col=mix(col,c2,smoothstep(.6,.75,fbm(x*3.+8.,4))*.4);
  col*=.8+.3*lam;
  return mix(col,c3,smoothstep(.62,.8,fbm(vec2(x.x*.3,x.y*p.z*2.)+12.,4))*.5);
}
vec3 glaze(vec2 u){
  vec3 col=mix(c0,c1,smoothstep(.3,.7,fbm(u*p.y+2.,5))*min(p.x*2.,1.));
  col=mix(col,c2,smoothstep(.6,.8,fbm(u*p.y*3.+9.,4))*p.x);
  return col*(1.-step(1.-p.z*.002,h12(floor(u*1600.)+uSeed))*.3);
}
vec3 hexm(vec2 u){
  float nx=p.x, ny=floor(nx*1.1547*.5+.5)*2., sx=1./nx, sy=1./ny;
  float d1=9., d2=9.; vec2 cid=vec2(0.); float rr=floor(u.y/sy);
  for(int j=-1;j<=1;j++){ float row=rr+float(j), off=mod(row,2.)*.5, cc=floor(u.x/sx-off);
    for(int k=-1;k<=1;k++){ float cl=cc+float(k); vec2 ctr=vec2((cl+off+.5)*sx,(row+.5)*sy);
      float dl=length((u-ctr)/vec2(sx,sy*1.1547));
      if(dl<d1){ d2=d1; d1=dl; cid=vec2(mod(cl,nx),mod(row,ny)); } else if(dl<d2) d2=dl; } }
  vec3 col=mix(c0,c1,h12(cid+uSeed)*.8);
  float f=fbm(u*nx*.35+cid*1.7,5); col=mix(col,c2,(1.-smoothstep(0.,.03,abs(f-.5)))*.5);
  return mix(col,c3,1.-smoothstep(p.y,p.y+.03,d2-d1));
}
vec3 fluted(vec2 u){
  float fr=fract(u.y*p.x);
  float groove=smoothstep(0.,.07,fr)*smoothstep(1.,.93,fr);
  vec3 col=mix(c0,c1,smoothstep(.3,.7,fbm(u*4.,4))*.5);
  return col*(.8+.3*(1.-fr)*groove)*mix(.72,1.,groove);
}
vec3 speckle(vec2 u){
  vec3 col=mix(c0,c1,smoothstep(.3,.7,fbm(u*p.z+3.,5))*.6);
  for(int L=0;L<2;L++){ vec2 x=u*(240.+float(L)*300.)/p.y, i=floor(x), f=fract(x);
    float hh=h12(i+float(L)*7.+uSeed);
    if(hh<p.x*.5){ float d=length(f-h22(i+uSeed+float(L))); if(d<.16+.15*h12(i+2.)) col=mix(col,hh<p.x*.25?c2:c3,.8); } }
  return col*(.97+.05*gn(u*900.));
}
/* seamless noise for wallpapers: lattice wraps every P cells */
float hp(vec2 i,vec2 P){ return h12(mod(i,P)+uSeed); }
float vnp(vec2 x,vec2 P){ vec2 i=floor(x),f=fract(x); vec2 u=f*f*(3.-2.*f);
  return mix(mix(hp(i,P),hp(i+vec2(1,0),P),u.x),mix(hp(i+vec2(0,1),P),hp(i+vec2(1,1),P),u.x),u.y); }
float fbmp(vec2 x,vec2 P,int oc){ float s=0.,a=.5,n=0.; for(int i=0;i<6;i++){ if(i>=oc)break; s+=a*vnp(x,P); n+=a; x*=2.; P*=2.; a*=.5; } return s/n; }
float sdBox(vec2 p,vec2 b){ vec2 d=abs(p)-b; return length(max(d,0.))+min(max(d.x,d.y),0.); }
vec3 wallpaper(vec2 u){
  int m=int(p.x+.5);
  float paper=.975+.035*vnp(u*vec2(160.,160.),vec2(160.));
  if(m==0){ // linen / grasscloth: fine horizontal fibres
    float fib=vnp(vec2(u.x*8.,u.y*360.),vec2(8.,360.)), fib2=vnp(vec2(u.x*50.,u.y*900.),vec2(50.,900.)), cl=fbmp(u*4.,vec2(4.),4);
    vec3 col=mix(c0,c1,smoothstep(.3,.7,cl)*.6*p.z);
    col=mix(col,c2,smoothstep(.55,.9,fib)*.5*p.z);
    return col*(.92+.12*fib2);
  }
  if(m==1){ // limewash: soft cloudy brushwork
    float a=fbmp(u*5.,vec2(5.),6), b=fbmp(u*13.,vec2(13.),5);
    vec3 col=mix(c0,c1,smoothstep(.32,.72,a)*p.z);
    return mix(col,c2,smoothstep(.55,.8,b)*.35*p.z)*paper;
  }
  if(m==2){ // pinstripe
    float s=fract(u.x*p.y), line=smoothstep(.0,.015,s)*(1.-smoothstep(.045,.06,s));
    return mix(c0,c1,line*p.z)*paper;
  }
  // arches motif
  vec2 g=u*vec2(p.y,p.y), f=fract(g)-.5; f.y=-f.y;
  float d=min(sdBox(f-vec2(0.,-.1),vec2(.2,.3)),length(f-vec2(0.,.2))-.2);
  float line=1.-smoothstep(.012,.022,abs(d));
  float fill=1.-smoothstep(-.01,.0,d);
  vec3 col=mix(c0,c2,fill*.25);
  return mix(col,c1,line*p.z)*paper;
}
void main(){
  vec2 u=uReg.xy+vUv*uReg.zw; vec3 c;
  if(uT==0) c=marble(u); else if(uT==1) c=travertine(u); else if(uT==2) c=concrete(u); else if(uT==3) c=wood(u);
  else if(uT==4) c=terrazzo(u); else if(uT==5) c=relief(u); else if(uT==6) c=glaze(u); else if(uT==7) c=hexm(u);
  else if(uT==8) c=fluted(u); else if(uT==10) c=wallpaper(u); else c=speckle(u);
  o=vec4(clamp(c,0.,1.),1.);
}`;

const FS_TILE = `#version 300 es
precision highp float; in vec2 vUv; out vec4 o;
uniform sampler2D uPhoto,uMask,uShade,uTex,uTop;
uniform vec2 uWork,uTile,uOrig; uniform mat3 uG;
uniform float uSlab,uGrout,uAng,uGloss,uLight,uSplit,uHor,uRefl,uVar,uImg,uCont,uFloor,uFlip,uDepth,uBright;
uniform vec3 uGroutCol; uniform int uPat;
${GLSL_NOISE}
void main(){
  vec2 uv=vec2(vUv.x,1.-vUv.y);
  if(uv.x<uSplit) discard;
  float a=texture(uMask,uv).r; if(a<.003) discard;
  vec2 wp=uv*uWork;
  vec3 pl=uG*vec3(wp,1.); if(pl.z<=1e-9) discard;
  vec2 P0=pl.xy/pl.z*100.;
  float cs=cos(uAng), sn=sin(uAng);
  vec2 P=vec2(cs*P0.x+sn*P0.y,-sn*P0.x+cs*P0.y)+uOrig;
  vec2 dPx=dFdx(P), dPy=dFdy(P);
  vec2 sz=uTile, loc=vec2(0.), id=vec2(0.); float vert=0.;
  if(uPat==3){
    float L=max(sz.x,sz.y), W=min(sz.x,sz.y), n=max(1.,floor(L/W+.5));
    vec2 q=mat2(.70710678,.70710678,-.70710678,.70710678)*P/W; float a0=floor((q.x+q.y)*.5), b0=floor((q.x-q.y)/(2.*n)); bool found=false;
    for(int i=-9;i<=1;i++){ if(found) break; if(float(i)<-n-2.) continue;
      for(int j=-1;j<=1;j++){ vec2 org=(a0+float(i))*vec2(1.)+(b0+float(j))*vec2(n,-n); vec2 r=q-org;
        if(r.x>=0.&&r.x<n&&r.y>=0.&&r.y<1.){ loc=r*W; id=org; vert=0.; found=true; break; }
        if(r.x>=0.&&r.x<1.&&r.y>=1.&&r.y<1.+n){ loc=vec2(r.y-1.,r.x)*W; id=org+vec2(.37,.71); vert=1.; found=true; break; } } }
    sz=vec2(n*W,W);
  } else {
    vec2 qq=P/sz; float row=floor(qq.y);
    if(uPat==1) qq.x+=row*.5; else if(uPat==2) qq.x+=mod(row,3.)/3.;
    id=floor(qq); loc=fract(qq)*sz;
  }
  vec2 l=loc, gx=dPx, gy=dPy;
  if(vert>.5){ gx=gx.yx; gy=gy.yx; }
  bool flip=uFlip>.5 && h12(id+3.9)>.5;
  if(flip){ l=sz-l; gx=-gx; gy=-gy; }
  vec2 suv;
  if(uCont>.5){ suv=P/uSlab; gx=dPx/uSlab; gy=dPy/uSlab; }
  else if(uImg>.5){ suv=l/sz; gx/=sz; gy/=sz; }
  else { vec2 off=floor(h22(id+vec2(13.1,7.7))*max(vec2(uSlab)-sz,vec2(0.))); suv=(l+off)/uSlab; gx/=uSlab; gy/=uSlab; }
  vec3 alb=textureGrad(uTex,suv,gx,gy).rgb;
  alb=pow(alb,vec3(2.2))*(1.+(h12(id+9.2)-.5)*uVar);
  float e=min(min(loc.x,sz.x-loc.x),min(loc.y,sz.y-loc.y));
  float fw=max(.5*(length(dPx)+length(dPy)),1e-4), gh=uGrout*.5;
  float gm=uGrout>.01?1.-smoothstep(gh-fw*.6,gh+fw*.6,e):0.;
  float bev=uCont>.5?1.:mix(1.-.4*uDepth,1.,smoothstep(gh,gh+max(.25,fw*1.2)*(.4+uDepth*1.2),e));
  vec3 gcol=pow(uGroutCol,vec3(2.2))*(1.-.5*uDepth);
  vec3 s=mix(alb*bev,gcol,gm);
  float tiny=uCont>.5?0.:smoothstep(.06,.3,fw/min(sz.x,sz.y));
  s=mix(s,mix(alb,gcol,clamp(uGrout*(1./sz.x+1./sz.y),0.,.5)),tiny);
  vec3 sh=texture(uShade,uv).rgb*2.;
  vec3 lit=s*mix(vec3(1.),sh,uLight);
  if(uFloor>.5 && uGloss>.01 && uRefl>.01){
    float yc=texture(uTop,vec2(uv.x,.5)).r*uWork.y, dy=wp.y-yc, ry=yc-dy*.92;
    float fres=pow(clamp(1.-(wp.y-uHor)/max(uWork.y-uHor,1.),0.,1.),2.);
    float k=uGloss*uRefl*mix(.07,.55,fres);
    if(ry>1. && dy>0.){
      float lod=mix(4.5,1.,uGloss)+dy/uWork.y*7.;
      vec3 rc=pow(textureLod(uPhoto,vec2(uv.x,ry/uWork.y),lod).rgb,vec3(2.2));
      k*=smoothstep(0.,uWork.y*.04,ry);
      lit=lit*(1.-k*.6)+rc*k;
    }
  }
  lit*=uBright;
  float lum=dot(sh,vec3(.299,.587,.114));
  lit+=vec3(max(lum-1.15,0.))*uGloss*.6;
  o=vec4(pow(max(lit,0.),vec3(1./2.2))*a,a);
}`;

const GL = {
  init(canvas) {
    const gl = canvas.getContext('webgl2', { antialias: false, premultipliedAlpha: true, alpha: false, preserveDrawingBuffer: false });
    if (!gl) return false;
    this.gl = gl;
    this.aniso = gl.getExtension('EXT_texture_filter_anisotropic');
    this.maxTex = gl.getParameter(gl.MAX_TEXTURE_SIZE);
    const buf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    this.vao = gl.createVertexArray(); gl.bindVertexArray(this.vao);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    this.pBase = this.prog(FS_BASE); this.pBake = this.prog(FS_BAKE); this.pTile = this.prog(FS_TILE);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    this.white = this.tex1(1, 1, new Uint8Array([128, 128, 128, 255]), gl.RGBA);
    return true;
  },
  prog(fs) {
    const gl = this.gl;
    const sh = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; };
    const p = gl.createProgram();
    gl.attachShader(p, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(p, sh(gl.FRAGMENT_SHADER, fs));
    gl.bindAttribLocation(p, 0, 'a'); gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    const u = {}; const n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < n; i++) { const inf = gl.getActiveUniform(p, i); u[inf.name.replace(/\[0\]$/, '')] = gl.getUniformLocation(p, inf.name); }
    return { p, u };
  },
  tex1(w, h, data, fmt) {
    const gl = this.gl; const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, fmt === gl.RGBA ? gl.RGBA8 : gl.R8, w, h, 0, fmt, gl.UNSIGNED_BYTE, data);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return t;
  },
  photoTex(source) {
    const gl = this.gl; if (this.photo) gl.deleteTexture(this.photo);
    const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, source);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    this.photo = t;
  },
  maskTex(s) {
    const gl = this.gl;
    if (!s.maskTex) s.maskTex = this.tex1(W.w, W.h, null, gl.RED);
    gl.bindTexture(gl.TEXTURE_2D, s.maskTex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    const hi = s.maskHi && s.maskHiV === s.v && W.hi;
    if (hi) gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, W.hi.w, W.hi.h, 0, gl.RED, gl.UNSIGNED_BYTE, s.maskHi);
    else gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, W.w, W.h, 0, gl.RED, gl.UNSIGNED_BYTE, s.mask);
  },
  shadeTex(s, w, h, data) {
    const gl = this.gl;
    if (!s.shadeTex) s.shadeTex = this.tex1(w, h, null, gl.RGBA);
    gl.bindTexture(gl.TEXTURE_2D, s.shadeTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, data);
  },
  topTex(s, data) {
    const gl = this.gl;
    if (!s.topTex) { s.topTex = gl.createTexture(); }
    gl.bindTexture(gl.TEXTURE_2D, s.topTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, data.length, 1, 0, gl.RED, gl.FLOAT, data);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  },
  freeSurface(s) { const gl = this.gl; for (const k of ['maskTex', 'shadeTex', 'topTex']) if (s[k]) { gl.deleteTexture(s[k]); s[k] = null; } },
  fbo(w, h) {
    const gl = this.gl; const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    const f = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, f);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
    return { f, t, w, h };
  },
  setBake(prod, seed, reg) {
    const gl = this.gl, P = this.pBake, u = P.u, x = prod.tex;
    gl.useProgram(P.p);
    gl.uniform1i(u.uT, x.t);
    ['c0', 'c1', 'c2', 'c3'].forEach((k, i) => gl.uniform3fv(u[k], hex3(x.c[i] || '#000000')));
    gl.uniform4fv(u.p, x.p); gl.uniform4fv(u.q, x.q || [0, 0, 0, 0]); gl.uniform4fv(u.uReg, reg); gl.uniform1f(u.uSeed, seed);
  },
  /* Bake a product's procedural slab into a mipmapped texture. */
  bake(prod) {
    const gl = this.gl;
    const size = Math.min(this.maxTex, MOBILE ? 1024 : 2048);
    const vp = gl.getParameter(gl.VIEWPORT), blend = gl.isEnabled(gl.BLEND), prevFb = gl.getParameter(gl.FRAMEBUFFER_BINDING), prevProg = gl.getParameter(gl.CURRENT_PROGRAM);
    const fb = this.fbo(size, size);
    gl.viewport(0, 0, size, size); gl.disable(gl.BLEND);
    this.setBake(prod, 11.7, [0, 0, 1, 1]);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.deleteFramebuffer(fb.f);
    gl.bindTexture(gl.TEXTURE_2D, fb.t);
    const wrap = prod.cont ? gl.REPEAT : gl.CLAMP_TO_EDGE;
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrap); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrap);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    if (this.aniso) gl.texParameterf(gl.TEXTURE_2D, this.aniso.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(8, gl.getParameter(this.aniso.MAX_TEXTURE_MAX_ANISOTROPY_EXT)));
    gl.bindFramebuffer(gl.FRAMEBUFFER, prevFb); gl.viewport(vp[0], vp[1], vp[2], vp[3]); if (blend) gl.enable(gl.BLEND); gl.useProgram(prevProg);
    return fb.t;
  },
  imageTex(img) {
    const gl = this.gl; const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, img);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    if (this.aniso) gl.texParameterf(gl.TEXTURE_2D, this.aniso.TEXTURE_MAX_ANISOTROPY_EXT, 8);
    return t;
  },
  /* Small swatch of a product into a 2D canvas: a few tiles with joints. */
  thumb(prod, canvas, px = 168) {
    const gl = this.gl; canvas.width = canvas.height = px;
    const ctx = canvas.getContext('2d');
    const span = prod.cont ? 60 : Math.max(prod.size[0], prod.size[1]) * (prod.size[0] === prod.size[1] ? 1.6 : 1.1);
    const tw = prod.size[1], th = prod.size[0];
    if (prod.image) { ctx.drawImage(prod.image, 0, 0, px, px); }
    else {
      const vp = gl.getParameter(gl.VIEWPORT), prevFb = gl.getParameter(gl.FRAMEBUFFER_BINDING);
      const fb = this.fbo(px, px); gl.viewport(0, 0, px, px); gl.disable(gl.BLEND);
      const s = Math.min(1, span / prod.slab);
      this.setBake(prod, 11.7, [0.08, 0.08, s, s]);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      const buf = new Uint8Array(px * px * 4); gl.readPixels(0, 0, px, px, gl.RGBA, gl.UNSIGNED_BYTE, buf);
      gl.bindFramebuffer(gl.FRAMEBUFFER, prevFb); gl.deleteFramebuffer(fb.f); gl.deleteTexture(fb.t); gl.viewport(vp[0], vp[1], vp[2], vp[3]);
      ctx.putImageData(new ImageData(new Uint8ClampedArray(buf.buffer), px, px), 0, 0);
    }
    if (!prod.cont) {
      const k = px / span; ctx.strokeStyle = prod.groutColor || 'rgba(140,135,128,.9)'; ctx.lineWidth = Math.max(1, px / 90);
      ctx.beginPath();
      const portrait = prod.portrait;
      const sx = (portrait ? th : tw) * k, sy = (portrait ? tw : th) * k;
      for (let y = sy * 0.55, r = 0; y < px; y += sy, r++) { ctx.moveTo(0, y); ctx.lineTo(px, y); }
      for (let r = -1; r * sy < px; r++) {
        const off = prod.look === 'parquet' ? (r % 2 ? sx * 0.5 : 0) : 0;
        for (let x = sx * 0.4 + off - sx; x < px; x += sx) { const y0 = sy * 0.55 + r * sy; ctx.moveTo(x, Math.max(0, y0)); ctx.lineTo(x, Math.min(px, y0 + sy)); }
      }
      ctx.stroke();
    }
  }
};
const MOBILE = Math.min(screen.width, screen.height) < 700;
/* ================================================================ vision
   Line segments -> vanishing points -> camera; plane homographies for floor
   and walls; mask refinement; lighting transfer maps.                     */
const W = { w: 0, h: 0, img: null, gray: null, half: null, cam: null, f: 0 };

function boxBlur1(src, w, h, r, horiz) {
  const out = new Float32Array(src.length);
  if (r < 1) { out.set(src); return out; }
  const inv = 1 / (2 * r + 1);
  if (horiz) {
    for (let y = 0; y < h; y++) {
      const o = y * w; let acc = src[o] * (r + 1);
      for (let i = 1; i <= r; i++) acc += src[o + Math.min(i, w - 1)];
      for (let x = 0; x < w; x++) {
        out[o + x] = acc * inv;
        acc += src[o + Math.min(x + r + 1, w - 1)] - src[o + Math.max(x - r, 0)];
      }
    }
  } else {
    for (let x = 0; x < w; x++) {
      let acc = src[x] * (r + 1);
      for (let i = 1; i <= r; i++) acc += src[Math.min(i, h - 1) * w + x];
      for (let y = 0; y < h; y++) {
        out[y * w + x] = acc * inv;
        acc += src[Math.min(y + r + 1, h - 1) * w + x] - src[Math.max(y - r, 0) * w + x];
      }
    }
  }
  return out;
}
function blur(src, w, h, r, passes = 3) {
  let a = src; const rr = Math.max(1, Math.round(r / Math.sqrt(passes)));
  for (let i = 0; i < passes; i++) { a = boxBlur1(a, w, h, rr, true); a = boxBlur1(a, w, h, rr, false); }
  return a;
}
function boxMean(src, w, h, r) { return boxBlur1(boxBlur1(src, w, h, r, true), w, h, r, false); }

/* Grey-guided filter: snaps a soft mask to real edges in the photo. */
function guidedFilter(I, p, w, h, r, eps) {
  const n = w * h, Ip = new Float32Array(n), II = new Float32Array(n);
  for (let i = 0; i < n; i++) { Ip[i] = I[i] * p[i]; II[i] = I[i] * I[i]; }
  const mI = boxMean(I, w, h, r), mp = boxMean(p, w, h, r), mIp = boxMean(Ip, w, h, r), mII = boxMean(II, w, h, r);
  const a = new Float32Array(n), b = new Float32Array(n);
  for (let i = 0; i < n; i++) { const cov = mIp[i] - mI[i] * mp[i], v = mII[i] - mI[i] * mI[i]; a[i] = cov / (v + eps); b[i] = mp[i] - a[i] * mI[i]; }
  const ma = boxMean(a, w, h, r), mb = boxMean(b, w, h, r), q = new Float32Array(n);
  for (let i = 0; i < n; i++) q[i] = ma[i] * I[i] + mb[i];
  return q;
}

/* ---------- line segment detector (region growing on gradient angle) ---- */
function detectSegments(gray, w, h) {
  const n = w * h, gx = new Float32Array(n), gy = new Float32Array(n), mag = new Float32Array(n);
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
    const i = y * w + x;
    const a = gray[i - w - 1], b = gray[i - w], c = gray[i - w + 1], d = gray[i - 1], f = gray[i + 1], g = gray[i + w - 1], hh = gray[i + w], k = gray[i + w + 1];
    const X = (c + 2 * f + k) - (a + 2 * d + g), Y = (g + 2 * hh + k) - (a + 2 * b + c);
    gx[i] = X; gy[i] = Y; mag[i] = Math.hypot(X, Y);
  }
  const sorted = Float32Array.from(mag).sort();
  const thr = Math.max(0.12, sorted[Math.floor(n * 0.86)]);
  const ang = new Float32Array(n);
  for (let i = 0; i < n; i++) ang[i] = Math.atan2(gx[i], -gy[i]);
  const used = new Uint8Array(n);
  const order = [];
  for (let i = 0; i < n; i++) if (mag[i] > thr) order.push(i);
  order.sort((p, q) => mag[q] - mag[p]);
  const tol = 22.5 * Math.PI / 180, segs = [], minLen = Math.max(14, 0.035 * Math.max(w, h));
  const angDiff = (a, b) => { let d = Math.abs(a - b) % Math.PI; return d > Math.PI / 2 ? Math.PI - d : d; };
  for (const s of order) {
    if (used[s]) continue;
    const reg = [s]; used[s] = 1;
    let sc = Math.cos(2 * ang[s]), ss = Math.sin(2 * ang[s]), ra = ang[s];
    for (let k = 0; k < reg.length; k++) {
      const i = reg[k], x = i % w, y = (i / w) | 0;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const xx = x + dx, yy = y + dy; if (xx < 1 || yy < 1 || xx >= w - 1 || yy >= h - 1) continue;
        const j = yy * w + xx; if (used[j] || mag[j] <= thr) continue;
        if (angDiff(ang[j], ra) < tol) { used[j] = 1; reg.push(j); sc += Math.cos(2 * ang[j]); ss += Math.sin(2 * ang[j]); ra = Math.atan2(ss, sc) / 2; }
      }
      if (reg.length > 6000) break;
    }
    if (reg.length < 10) continue;
    let mx = 0, my = 0, wsum = 0;
    for (const i of reg) { const m = mag[i]; mx += (i % w) * m; my += ((i / w) | 0) * m; wsum += m; }
    mx /= wsum; my /= wsum;
    let sxx = 0, syy = 0, sxy = 0;
    for (const i of reg) { const m = mag[i], dx = (i % w) - mx, dy = ((i / w) | 0) - my; sxx += m * dx * dx; syy += m * dy * dy; sxy += m * dx * dy; }
    const tr = sxx + syy, dt = Math.sqrt(Math.max(0, (sxx - syy) ** 2 + 4 * sxy * sxy));
    const l1 = (tr + dt) / 2, l2 = (tr - dt) / 2;
    if (l1 <= 0 || l2 / l1 > 0.02) continue;
    const th = 0.5 * Math.atan2(2 * sxy, sxx - syy), dx = Math.cos(th), dy = Math.sin(th);
    let lo = Infinity, hi = -Infinity;
    for (const i of reg) { const t = ((i % w) - mx) * dx + (((i / w) | 0) - my) * dy; if (t < lo) lo = t; if (t > hi) hi = t; }
    const len = hi - lo; if (len < minLen) continue;
    segs.push({ x1: mx + dx * lo, y1: my + dy * lo, x2: mx + dx * hi, y2: my + dy * hi, mx, my, dx, dy, len });
  }
  return segs;
}

/* ---------- camera from vanishing points ---------- */
function makeCam(f, cx, cy, M, hc = 1.45) {
  const K = [f, 0, cx, 0, f, cy, 0, 0, 1];
  return { f, cx, cy, M, K, KM: M3.mul(K, M), hc, theta: 0 };
}
function camFromVertical(f, cx, cy, rv) {
  rv = V3.norm(rv); if (rv[1] < 0) rv = V3.mul(rv, -1);
  const zc = V3.norm(V3.sub([0, 0, 1], V3.mul(rv, rv[2])));
  const xc = V3.cross(rv, zc);
  return makeCam(f, cx, cy, M3.cols(xc, rv, zc));
}
function estimateCamera(segs, w, h, fGuess) {
  const f = fGuess || 0.71 * Math.max(w, h), cx = w / 2, cy = h / 2;
  const toN = (x, y) => [(x - cx) / f, (y - cy) / f, 1];
  const L = segs.map((s) => { const l = V3.cross(toN(s.x1, s.y1), toN(s.x2, s.y2)); const n = Math.hypot(l[0], l[1]); return { s, l: l.map((v) => v / n), m: toN(s.mx, s.my), d: [s.dx, s.dy] }; });
  const vert = L.filter((o) => Math.abs(o.d[1]) > Math.cos(32 * Math.PI / 180));
  const err = (o, v) => {
    let dx = v[0] - o.m[0] * v[2], dy = v[1] - o.m[1] * v[2]; const n = Math.hypot(dx, dy); if (n < 1e-12) return 0;
    return Math.acos(clamp(Math.abs(dx * o.d[0] + dy * o.d[1]) / n, 0, 1));
  };
  const score = (v) => { let sc = 0; for (const o of vert) if (err(o, v) < 0.035) sc += o.s.len; return sc; };
  let best = [0, 1, 0], bestS = score(best);
  const tryV = (v) => { const n = V3.len(v); if (n < 1e-12) return; v = V3.mul(v, 1 / n); if (v[1] < 0) v = V3.mul(v, -1); if (v[1] < 0.6) return; const s = score(v); if (s > bestS) { bestS = s; best = v; } };
  const vs = vert.slice().sort((a, b) => b.s.len - a.s.len).slice(0, 40);
  for (let i = 0; i < vs.length; i++) for (let j = i + 1; j < vs.length; j++) tryV(V3.cross(vs[i].l, vs[j].l));
  const inl = vert.filter((o) => err(o, best) < 0.035);
  let rv = [0, Math.cos(0.07), Math.sin(0.07)], conf = 0;
  if (inl.length >= 2 && bestS > 0.25 * h) {
    const S = [0, 0, 0, 0, 0, 0, 0, 0, 0];
    for (const o of inl) { const l = o.l, wt = o.s.len; for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) S[a * 3 + b] += wt * l[a] * l[b]; }
    const E = eig3(S); let k = 0; for (let i = 1; i < 3; i++) if (E.vals[i] < E.vals[k]) k = i;
    rv = E.vec(k); if (rv[1] < 0) rv = V3.mul(rv, -1);
    conf = Math.min(1, bestS / h);
    // implausible tilt -> fall back to a gentle downward pitch
    if (rv[1] < 0.8) rv = [0, Math.cos(0.07), Math.sin(0.07)];
  }
  const cam = camFromVertical(f, cx, cy, rv);
  cam.vconf = conf;
  // dominant horizontal (Manhattan) direction -> grid yaw
  const bins = new Float32Array(72); const MT = M3.T(cam.M); const others = L.filter((o) => !inl.includes(o));
  const items = [];
  for (const o of others) {
    const nw = M3.vec(MT, o.l); const nn = V3.len(nw); const hz = Math.hypot(nw[0], nw[2]) / nn;
    if (hz < 0.25) continue;
    const a4 = (4 * Math.atan2(-nw[2], nw[0]) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI);
    const wt = o.s.len * hz; items.push([a4, wt]); bins[Math.floor(a4 / (2 * Math.PI) * 72) % 72] += wt;
  }
  let theta = 0, tconf = 0;
  if (items.length >= 3) {
    let bi = 0, bv = -1;
    for (let i = 0; i < 72; i++) { const v = bins[(i + 71) % 72] + 2 * bins[i] + bins[(i + 1) % 72]; if (v > bv) { bv = v; bi = i; } }
    const c = (bi + 0.5) / 72 * 2 * Math.PI; let sx = 0, sy = 0, tot = 0;
    for (const [a, wt] of items) { tot += wt; let d = a - c; d = Math.atan2(Math.sin(d), Math.cos(d)); if (Math.abs(d) < 0.35) { sx += wt * Math.cos(a); sy += wt * Math.sin(a); } }
    theta = -Math.atan2(sy, sx) / 4; tconf = (Math.hypot(sx, sy)) / (tot || 1);
    if (tconf < 0.18) theta = 0;
  }
  cam.theta = theta; cam.tconf = tconf;
  return cam;
}
function camRotatePitch(cam, d) {
  const c = Math.cos(d), s = Math.sin(d), R = [1, 0, 0, 0, c, -s, 0, s, c];
  const M = M3.mul(R, cam.M); const nc = makeCam(cam.f, cam.cx, cam.cy, M, cam.hc); nc.theta = cam.theta; nc.vconf = cam.vconf; return nc;
}
const floorDir = (cam, u, v) => { const c = Math.cos(cam.theta), s = Math.sin(cam.theta); return [c * u - s * v, 0, s * u + c * v]; };
function planeH(cam, d1, d2, o) { return M3.norm(M3.mul(cam.KM, M3.cols(d1, d2, o))); }
function floorH(cam) { return planeH(cam, floorDir(cam, 1, 0), floorDir(cam, 0, 1), [0, cam.hc, 0]); }
function counterH(cam, height = 0.9) { return planeH(cam, floorDir(cam, 1, 0), floorDir(cam, 0, 1), [0, cam.hc - Math.min(height, cam.hc - 0.15), 0]); }
function ceilH(cam, height = 2.7) { return planeH(cam, floorDir(cam, 1, 0), floorDir(cam, 0, 1), [0, cam.hc - height, 0]); }
function horizonLine(cam) { const KinvT = M3.T(M3.inv(cam.K)); return M3.vec(KinvT, M3.vec(cam.M, [0, 1, 0])); }

/* Make sure every floor pixel sits below the horizon (else pitch is off). */
function fitPitchToFloor(cam, mask) {
  const pts = [];
  for (let y = 0; y < W.h; y += 3) for (let x = 0; x < W.w; x += 3) if (mask[y * W.w + x] > 127) pts.push([x, y]);
  if (pts.length < 50) return cam;
  const margin = 0.03 * W.h;
  const bad = (c) => { const l = horizonLine(c); const n = Math.hypot(l[0], l[1]); let b = 0; for (const [x, y] of pts) if ((l[0] * x + l[1] * y + l[2]) / n < margin) b++; return b / pts.length; };
  let c = cam, b = bad(c);
  if (b < 0.01) return c;
  const up = camRotatePitch(cam, 0.01), dir = bad(up) < b ? 0.01 : -0.01;
  for (let i = 0; i < 60 && b > 0.01; i++) { c = camRotatePitch(c, dir); b = bad(c); }
  return c;
}

/* ---------- walls ---------- */
function columnProfile(mask, top) {
  const xs = [], ys = [];
  for (let x = 0; x < W.w; x += 2) {
    let found = -1, cnt = 0;
    if (top) { for (let y = 0; y < W.h; y++) if (mask[y * W.w + x] > 127) { if (found < 0) found = y; cnt++; } }
    else { for (let y = W.h - 1; y >= 0; y--) if (mask[y * W.w + x] > 127) { if (found < 0) found = y; cnt++; } }
    if (found >= 0 && cnt > 6) { xs.push(x); ys.push(found); }
  }
  return { xs, ys };
}
function lineFitL1(xs, ys, i0, i1) {
  if (i1 - i0 < 6) return { cost: Infinity };
  let use = null, m = 0, b = 0;
  for (let pass = 0; pass < 3; pass++) {
    let n = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (let i = i0; i < i1; i++) { if (use && !use[i - i0]) continue; n++; sx += xs[i]; sy += ys[i]; sxx += xs[i] * xs[i]; sxy += xs[i] * ys[i]; }
    if (n < 4) break;
    const d = n * sxx - sx * sx; m = d ? (n * sxy - sx * sy) / d : 0; b = (sy - m * sx) / n;
    const res = []; for (let i = i0; i < i1; i++) res.push(Math.abs(ys[i] - (m * xs[i] + b)));
    const med = res.slice().sort((p, q) => p - q)[res.length >> 1];
    use = res.map((r) => r <= Math.max(3, med * 2));
  }
  let cost = 0; for (let i = i0; i < i1; i++) cost += Math.min(Math.abs(ys[i] - (m * xs[i] + b)), 6);
  return { m, b, cost };
}
/* Split a wall mask at room corners: kinks in its ceiling (or skirting) line. */
function splitWallMask(mask, cam, depth = 0) {
  let prof = columnProfile(mask, true);
  if (prof.ys.filter((y) => y <= 2).length > prof.ys.length * 0.45) prof = columnProfile(mask, false);
  const keep = prof.ys.map((y) => y > 2 && y < W.h - 3);
  const xs = prof.xs.filter((_, i) => keep[i]), ys = prof.ys.filter((_, i) => keep[i]); const n = xs.length;
  if (n < 40 || depth > 1) return [mask];
  const one = lineFitL1(xs, ys, 0, n);
  let best = null;
  for (let k = Math.floor(n * 0.12); k < n * 0.88; k += 3) {
    const a = lineFitL1(xs, ys, 0, k), b = lineFitL1(xs, ys, k, n);
    if (!best || a.cost + b.cost < best.cost) best = { k, cost: a.cost + b.cost, a, b };
  }
  if (!best) return [mask];
  const ang = Math.abs(Math.atan(best.a.m) - Math.atan(best.b.m));
  if (!(best.cost < one.cost * 0.6 && ang > 0.08 && one.cost / n > 1)) return [mask];
  const xb = xs[best.k], yb = best.a.m * xb + best.a.b;
  const vv = M3.vec(cam.K, M3.vec(cam.M, [0, 1, 0]));
  const l = V3.cross([xb, yb, 1], vv);
  const A = new Uint8Array(mask.length), B = new Uint8Array(mask.length);
  for (let y = 0; y < W.h; y++) for (let x = 0; x < W.w; x++) {
    const i = y * W.w + x; if (!mask[i]) continue;
    const s = l[0] * x + l[1] * y + l[2];
    ((s > 0) === (l[0] > 0) ? B : A)[i] = mask[i];
  }
  const big = (m) => { let c = 0; for (let i = 0; i < m.length; i += 7) if (m[i] > 127) c++; return c * 7 > mask.length * 0.015; };
  const out = [];
  for (const m of [A, B]) if (big(m)) out.push(...splitWallMask(m, cam, depth + 1));
  return out.length ? out : [mask];
}
/* Wall plane: vertical, standing on the floor along the mask's contact line. */
function wallGeometry(mask, cam, floorMask) {
  const Hf = floorH(cam), Gf = M3.inv(Hf), hl = horizonLine(cam), hn = Math.hypot(hl[0], hl[1]);
  const below = (x, y) => (hl[0] * x + hl[1] * y + hl[2]) / hn > 4;
  const pts = [];
  for (let x = 0; x < W.w; x += 3) {
    let yb = -1; for (let y = W.h - 1; y >= 0; y--) if (mask[y * W.w + x] > 127) { yb = y; break; }
    if (yb < 0 || yb >= W.h - 3 || !below(x, yb)) continue;
    let contact = false;
    if (floorMask) { for (let d = 2; d < 12 && !contact; d += 2) { const yy = yb + d; if (yy < W.h && floorMask[yy * W.w + x] > 127) contact = true; } }
    else contact = true;
    if (contact) { const p = M3.ap(Gf, x, yb); if (p[2] > 0) pts.push([p[0], p[1]]); }
  }
  let dir = null, P0 = null;
  const fit = (P) => {
    if (P.length < 10) return null;
    let bestIn = [], tries = 0;
    while (tries++ < 120) {
      const a = P[(Math.random() * P.length) | 0], b = P[(Math.random() * P.length) | 0];
      const dx = b[0] - a[0], dy = b[1] - a[1], L = Math.hypot(dx, dy); if (L < 0.2) continue;
      const nx = -dy / L, ny = dx / L; const inl = P.filter((p) => Math.abs((p[0] - a[0]) * nx + (p[1] - a[1]) * ny) < 0.06);
      if (inl.length > bestIn.length) bestIn = inl;
    }
    if (bestIn.length < Math.max(8, P.length * 0.35)) return null;
    let mx = 0, my = 0; for (const p of bestIn) { mx += p[0]; my += p[1]; } mx /= bestIn.length; my /= bestIn.length;
    let sxx = 0, syy = 0, sxy = 0; for (const p of bestIn) { const dx = p[0] - mx, dy = p[1] - my; sxx += dx * dx; syy += dy * dy; sxy += dx * dy; }
    const th = 0.5 * Math.atan2(2 * sxy, sxx - syy);
    return { d: [Math.cos(th), Math.sin(th)], p: [mx, my] };
  };
  let r = fit(pts);
  if (!r) {
    const Gc = M3.inv(ceilH(cam)), cp = [];
    for (let x = 0; x < W.w; x += 3) {
      let yt = -1; for (let y = 0; y < W.h; y++) if (mask[y * W.w + x] > 127) { yt = y; break; }
      if (yt <= 2 || below(x, yt)) continue;
      const p = M3.ap(Gc, x, yt); if (p[2] > 0) cp.push([p[0], p[1]]);
    }
    r = fit(cp);
  }
  if (r) { dir = r.d; P0 = r.p; }
  else {
    // fronto-parallel guess through the lowest visible point
    let ly = -1, lx = W.w / 2;
    for (let y = W.h - 1; y >= 0 && ly < 0; y -= 2) for (let x = Math.floor(W.w * 0.2); x < W.w * 0.8; x += 4) if (mask[y * W.w + x] > 127) { ly = y; lx = x; break; }
    const p = ly > 0 && below(lx, ly) ? M3.ap(Gf, lx, ly) : null;
    const ax = floorDir(cam, 1, 0); dir = Math.abs(ax[0]) > Math.abs(floorDir(cam, 0, 1)[0]) ? [1, 0] : [0, 1];
    P0 = p && p[2] > 0 && Math.hypot(p[0], p[1]) < 15 ? [p[0], p[1]] : [0, 3.5];
  }
  // snap to the room's grid axes
  const a = Math.atan2(dir[1], dir[0]); const snap = Math.round(a / (Math.PI / 2)) * (Math.PI / 2);
  if (Math.abs(a - snap) < 0.2) dir = [Math.cos(snap), Math.sin(snap)];
  let d3 = floorDir(cam, dir[0], dir[1]); const o3 = [floorDir(cam, P0[0], P0[1])[0], cam.hc, floorDir(cam, P0[0], P0[1])[2]];
  let H = planeH(cam, d3, [0, -1, 0], o3);
  const p0 = M3.ap(H, 0, 1), p1 = M3.ap(H, 1, 1);
  if (p1[0] < p0[0]) { d3 = V3.mul(d3, -1); H = planeH(cam, d3, [0, -1, 0], o3); }
  return H;
}

/* ---------- surface maps ---------- */
function surfaceStats(s) {
  const G = M3.inv(s.H); s.G = G;
  if (!G) return;
  const dG = Math.abs(M3.det(G)); let area = 0, cnt = 0, sy = 0, minY = W.h;
  for (let y = 0; y < W.h; y++) {
    const r = y * W.w;
    for (let x = 0; x < W.w; x++) {
      const a = s.mask[r + x]; if (!a) continue;
      const w = G[6] * x + G[7] * y + G[8]; if (w <= 0) continue;
      area += (a / 255) * dG / (w * w * w); cnt++; sy += y; if (a > 127 && y < minY) minY = y;
    }
  }
  s.area = area; s.px = cnt; s.cy = cnt ? sy / cnt : 0;
  s.horizon = G[7] ? -(G[6] * W.w / 2 + G[8]) / G[7] : -1e4;
}
function computeTop(s) {
  const top = new Float32Array(W.w);
  for (let x = 0; x < W.w; x++) { let t = 1; for (let y = 0; y < W.h; y++) if (s.mask[y * W.w + x] > 127) { t = y / W.h; break; } top[x] = t; }
  const sm = new Float32Array(W.w);
  for (let x = 0; x < W.w; x++) { const a = []; for (let k = -3; k <= 3; k++) a.push(top[clamp(x + k, 0, W.w - 1)]); a.sort(); sm[x] = a[3]; }
  GL.topTex(s, sm);
}
function computeShade(s) {
  const hw = W.half.w, hh = W.half.h, n = hw * hh, lin = W.half.lin;
  const m = new Float32Array(n);
  for (let y = 0; y < hh; y++) for (let x = 0; x < hw; x++) {
    const sx = Math.min(W.w - 1, x * 2), sy = Math.min(W.h - 1, y * 2);
    m[y * hw + x] = s.mask[sy * W.w + sx] / 255;
  }
  const ch = [0, 1, 2].map((c) => { const a = new Float32Array(n); for (let i = 0; i < n; i++) a[i] = lin[i * 3 + c] * m[i]; return a; });
  const rS = Math.max(2, Math.round(hw * 0.007)), rB = Math.max(6, Math.round(hw * 0.045));
  const dS = blur(m, hw, hh, rS), dB = blur(m, hw, hh, rB);
  const bS = ch.map((a) => blur(a, hw, hh, rS)), bB = ch.map((a) => blur(a, hw, hh, rB));
  let mr = 0, mg = 0, mb = 0, ms = 0;
  for (let i = 0; i < n; i++) { const w = m[i]; if (w > 0.5) { mr += lin[i * 3] * w; mg += lin[i * 3 + 1] * w; mb += lin[i * 3 + 2] * w; ms += w; } }
  if (ms < 1) ms = 1;
  const mean = [mr / ms, mg / ms, mb / ms], ml = 0.299 * mean[0] + 0.587 * mean[1] + 0.114 * mean[2] + 1e-5;
  const out = new Uint8Array(n * 4), det = s.detail;
  for (let i = 0; i < n; i++) {
    const ds = dS[i] + 1e-5, db = dB[i] + 1e-5;
    const lr = lerp(bB[0][i] / db, bS[0][i] / ds, det), lg = lerp(bB[1][i] / db, bS[1][i] / ds, det), lb = lerp(bB[2][i] / db, bS[2][i] / ds, det);
    const L = 0.299 * lr + 0.587 * lg + 0.114 * lb + 1e-5;
    const k = L / ml;
    const tr = lerp(1, (lr / L) / (mean[0] / ml), 0.55), tg = lerp(1, (lg / L) / (mean[1] / ml), 0.55), tb = lerp(1, (lb / L) / (mean[2] / ml), 0.55);
    out[i * 4] = clamp(k * tr * 127.5, 0, 255); out[i * 4 + 1] = clamp(k * tg * 127.5, 0, 255); out[i * 4 + 2] = clamp(k * tb * 127.5, 0, 255); out[i * 4 + 3] = 255;
  }
  GL.shadeTex(s, hw, hh, out);
}
/* Rectangle on the plane whose corners become the perspective handles. */
function handleQuad(s) {
  const G = s.G || M3.inv(s.H); const P = [];
  const step = Math.max(2, Math.round(Math.sqrt(W.w * W.h / 4000)));
  for (let y = 0; y < W.h; y += step) for (let x = 0; x < W.w; x += step) if (s.mask[y * W.w + x] > 127) { const p = M3.ap(G, x, y); if (p[2] > 0) P.push(p); }
  if (P.length < 8) return null;
  const q = (arr, t) => arr[Math.floor(clamp(t, 0, 1) * (arr.length - 1))];
  const us = P.map((p) => p[0]).sort((a, b) => a - b), vs = P.map((p) => p[1]).sort((a, b) => a - b);
  let r = [q(us, 0.12), q(vs, 0.12), q(us, 0.88), q(vs, 0.88)];
  for (let it = 0; it < 12; it++) {
    const pts = [[r[0], r[1]], [r[2], r[1]], [r[2], r[3]], [r[0], r[3]]].map((p) => M3.ap(s.H, p[0], p[1]));
    const ok = pts.every((p) => p[2] > 0 && p[0] > 0.03 * W.w && p[0] < 0.97 * W.w && p[1] > 0.03 * W.h && p[1] < 0.97 * W.h);
    if (ok) return { rect: r, quad: pts.map((p) => [p[0], p[1]]) };
    const cx = (r[0] + r[2]) / 2, cy = (r[1] + r[3]) / 2; r = [lerp(cx, r[0], 0.85), lerp(cy, r[1], 0.85), lerp(cx, r[2], 0.85), lerp(cy, r[3], 0.85)];
  }
  return null;
}

/* ---------- mask helpers ---------- */
/* SAM low-res logits (4 x 256 x 256, padded 1024 frame) -> work-size logits */
function upLow(all, k) {
  const w = W.w, h = W.h, out = new Float32Array(w * h), base = k * 65536, s = 0.25;
  for (let y = 0; y < h; y++) {
    const v = clamp((y + 0.5) * s - 0.5, 0, 255), y0 = Math.floor(v), y1 = Math.min(255, y0 + 1), fy = v - y0;
    for (let x = 0; x < w; x++) {
      const u = clamp((x + 0.5) * s - 0.5, 0, 255), x0 = Math.floor(u), x1 = Math.min(255, x0 + 1), fx = u - x0;
      const a = all[base + y0 * 256 + x0], b = all[base + y0 * 256 + x1], c = all[base + y1 * 256 + x0], d = all[base + y1 * 256 + x1];
      out[y * w + x] = (a + (b - a) * fx) * (1 - fy) + (c + (d - c) * fx) * fy;
    }
  }
  return out;
}
/* The candidate sizes worth offering, smallest first. */
function levelOrder(r) {
  let ks = [0, 1, 2, 3].filter((k) => r.area[k] > 0.0005 && r.stab[k] > 0.5);
  if (!ks.includes(r.pick)) ks.push(r.pick);
  ks.sort((a, b) => r.area[a] - r.area[b]);
  const out = [];
  for (const k of ks) {
    const last = out[out.length - 1];
    if (last != null && Math.abs(r.area[k] - r.area[last]) < Math.max(0.004, r.area[last] * 0.04)) { if (k === r.pick) out[out.length - 1] = k; continue; }
    out.push(k);
  }
  return out;
}
function binMask(logits) { const m = new Uint8Array(logits.length); for (let i = 0; i < m.length; i++) if (logits[i] > 0) m[i] = 255; return m; }
function meanColor(m) {
  const d = W.img.data; let r = 0, g = 0, b = 0, n = 0;
  for (let i = 0; i < m.length; i += 3) if (m[i] > 127) { r += d[i * 4]; g += d[i * 4 + 1]; b += d[i * 4 + 2]; n++; }
  return n ? [r / n / 255, g / n / 255, b / n / 255] : [0, 0, 0];
}
const colorDist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) / Math.sqrt(3);
function coverOf(a, b) { let i = 0, n = 0; for (let k = 0; k < a.length; k += 2) if (a[k] > 127) { n++; if (b[k] > 127) i++; } return n ? i / n : 0; }
function logitsToMask(logits, refine = true) {
  const n = W.w * W.h, p = new Float32Array(n);
  for (let i = 0; i < n; i++) p[i] = 1 / (1 + Math.exp(-logits[i] * 1.6));
  const q = refine ? guidedFilter(W.gray, p, W.w, W.h, 4, 0.0012) : p;
  const m = new Uint8Array(n);
  for (let i = 0; i < n; i++) { const v = clamp((q[i] - 0.5) * 1.9 + 0.5, 0, 1); m[i] = v < 0.03 ? 0 : Math.round(v * 255); }
  return m;
}
function maskStats(m) {
  let area = 0, sx = 0, sy = 0, minX = W.w, maxX = 0, minY = W.h, maxY = 0, bottom = 0;
  for (let y = 0; y < W.h; y++) for (let x = 0; x < W.w; x++) if (m[y * W.w + x] > 127) {
    area++; sx += x; sy += y; if (x < minX) minX = x; if (x > maxX) maxX = x; if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (y >= W.h - Math.max(3, W.h * 0.02)) bottom++;
  }
  const bh = Math.max(3, Math.round(W.h * 0.02));
  return { area, frac: area / (W.w * W.h), cx: area ? sx / area / W.w : 0, cy: area ? sy / area / W.h : 0, minX, maxX, minY, maxY, wfrac: area ? (maxX - minX) / W.w : 0, bottom: bottom / (W.w * bh), top: minY / W.h };
}
function iou(a, b) { let i = 0, u = 0; for (let k = 0; k < a.length; k += 2) { const x = a[k] > 127, y = b[k] > 127; if (x && y) i++; if (x || y) u++; } return u ? i / u : 0; }

/* ---------- no-AI fallback: grow a region of similar colour from a tap ---------- */
function regionGrow(sx, sy, kind) {
  const w = W.w, h = W.h, n = w * h, d = W.img.data;
  const ch = [0, 1, 2].map((c) => { const a = new Float32Array(n); for (let i = 0; i < n; i++) a[i] = d[i * 4 + c] / 255; return blur(a, w, h, 2, 2); });
  const g = blur(W.gray, w, h, 1, 1), grad = new Float32Array(n);
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) { const i = y * w + x; grad[i] = Math.abs(g[i + 1] - g[i - 1]) + Math.abs(g[i + w] - g[i - w]); }
  const seed = Math.floor(clamp(sy, 0, h - 1)) * w + Math.floor(clamp(sx, 0, w - 1));
  let mr = 0, mg = 0, mb = 0, c = 0;
  for (let dy = -4; dy <= 4; dy++) for (let dx = -4; dx <= 4; dx++) { const x = clamp(Math.floor(sx) + dx, 0, w - 1), y = clamp(Math.floor(sy) + dy, 0, h - 1), i = y * w + x; mr += ch[0][i]; mg += ch[1][i]; mb += ch[2][i]; c++; }
  mr /= c; mg /= c; mb /= c;
  const hl = W.cam ? horizonLine(W.cam) : null, hn = hl ? Math.hypot(hl[0], hl[1]) : 1;
  const m = new Uint8Array(n), q = [seed]; m[seed] = 1; let cnt = 1;
  const T = 0.11, GT = 0.12;
  for (let k = 0; k < q.length; k++) {
    const i = q[k], x = i % w, y = (i / w) | 0;
    for (const j of [i - 1, i + 1, i - w, i + w]) {
      if (j < 0 || j >= n || m[j]) continue; const jx = j % w; if (Math.abs(jx - x) > 1) continue;
      if (grad[j] > GT) continue;
      const dc = Math.hypot(ch[0][j] - mr, ch[1][j] - mg, ch[2][j] - mb) / 1.732; if (dc > T) continue;
      if (kind === 'floor' && hl && (hl[0] * jx + hl[1] * ((j / w) | 0) + hl[2]) / hn < 2) continue;
      m[j] = 1; q.push(j); cnt++;
    }
  }
  if (cnt < n * 0.006) return null;
  let f = new Float32Array(n); for (let i = 0; i < n; i++) f[i] = m[i];
  f = blur(f, w, h, 4, 2);
  const p = new Float32Array(n); for (let i = 0; i < n; i++) p[i] = f[i] > 0.45 ? 1 : 0;
  const r = guidedFilter(W.gray, p, w, h, 4, 0.0012), out = new Uint8Array(n);
  for (let i = 0; i < n; i++) { const vv = clamp((r[i] - 0.5) * 1.9 + 0.5, 0, 1); out[i] = vv < 0.03 ? 0 : Math.round(vv * 255); }
  return out;
}
/* A plane fit is usable when the whole surface sits in front of the camera. */
function planeOK(H, mask) {
  const G = H && M3.inv(H); if (!G || !H.every(Number.isFinite)) return false;
  let pos = 0, tot = 0;
  for (let i = 0; i < mask.length; i += 53) if (mask[i] > 127) { tot++; const x = i % W.w, y = (i / W.w) | 0; if (G[6] * x + G[7] * y + G[8] > 0) pos++; }
  return tot > 0 && pos / tot > 0.97;
}
/* Fallback wall: facing the camera, standing where its lowest point meets the floor. */
function wallFacing(mask, cam) {
  const Gf = M3.inv(floorH(cam)), hl = horizonLine(cam), hn = Math.hypot(hl[0], hl[1]);
  let P0 = null;
  for (let y = W.h - 1; y >= 0 && !P0; y -= 2) for (let x = Math.floor(W.w * 0.15); x < W.w * 0.85; x += 4) {
    if (mask[y * W.w + x] < 128) continue;
    if ((hl[0] * x + hl[1] * y + hl[2]) / hn > 4) { const p = M3.ap(Gf, x, y); if (p[2] > 0 && Math.hypot(p[0], p[1]) < 12) P0 = [p[0], p[1]]; }
    break;
  }
  if (!P0) P0 = [0, 3.5];
  const xw = M3.vec(M3.T(cam.M), [1, 0, 0]); let d3 = V3.norm([xw[0], 0, xw[2]]);
  const o3 = [floorDir(cam, P0[0], P0[1])[0], cam.hc, floorDir(cam, P0[0], P0[1])[2]];
  return planeH(cam, d3, [0, -1, 0], o3);
}

/* Full-resolution edges. Surfaces are found at ~1024 px; drawing them on a
   2048 px photo with an upscaled mask leaves a soft halo of the old surface
   and thin seams where two surfaces meet. Here every surface and the
   "everything else" layer (furniture, windows, decor) are upscaled, snapped
   to the real edges of the full-size photo, and normalised together, so
   neighbouring walls and the floor meet with no gap and objects keep a
   crisp outline in front.                                                */
function hiResMasks(list) {
  if (!W.hi || !list.length) return;
  const { w, h, gray } = W.hi, n = w * h, sx = W.w / w, sy = W.h / h;
  const up = (m) => {
    const o = new Float32Array(n);
    for (let y = 0; y < h; y++) {
      const fy = Math.max(0, (y + 0.5) * sy - 0.5), y0 = Math.min(W.h - 1, Math.floor(fy)), y1 = Math.min(W.h - 1, y0 + 1), ty = fy - y0;
      for (let x = 0; x < w; x++) {
        const fx = Math.max(0, (x + 0.5) * sx - 0.5), x0 = Math.min(W.w - 1, Math.floor(fx)), x1 = Math.min(W.w - 1, x0 + 1), tx = fx - x0;
        const a = m[y0 * W.w + x0], b = m[y0 * W.w + x1], c = m[y1 * W.w + x0], d = m[y1 * W.w + x1];
        o[y * w + x] = ((a * (1 - tx) + b * tx) * (1 - ty) + (c * (1 - tx) + d * tx) * ty) / 255;
      }
    }
    return o;
  };
  const r = Math.max(3, Math.round(4 * w / W.w)), eps = 0.0009;
  const layers = list.map((s) => up(s.mask));
  const bg = new Float32Array(n);
  for (let i = 0; i < n; i++) { let t = 0; for (const L of layers) t += L[i]; bg[i] = Math.max(0, 1 - t); }
  layers.push(bg);
  const ref = layers.map((p) => { const q = guidedFilter(gray, p, w, h, r, eps); for (let i = 0; i < n; i++) q[i] = clamp(q[i], 0, 1); return q; });
  list.forEach((s, k) => {
    const q = ref[k], out = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      let t = 1e-6; for (const L of ref) t += L[i];
      const v = clamp((q[i] / t - 0.5) * 1.6 + 0.5, 0, 1);
      out[i] = v < 0.02 ? 0 : Math.round(v * 255);
    }
    s.maskHi = out; s.maskHiV = s.v;
  });
}
/* ====================================================== photo enhancement
   Runs on every uploaded photo before anything else, and only corrects the
   photo: it never adds, removes or reshapes anything in the room.
   1. colour balance  (shades-of-grey white balance, gently capped)
   2. exposure        (levels from robust percentiles + mid-tone gamma)
   3. shadows         (lifts dark areas with a local, edge-aware curve)
   4. noise           (edge-preserving guided smoothing, scaled to the noise)
   5. sharpness       (unsharp mask on brightness only, with a noise floor)
   Every step measures the photo first and does nothing when the photo is
   already fine, so a good photo comes out almost unchanged.              */
function enhancePhoto(canvas) {
  const w = canvas.width, h = canvas.height, n = w * h;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  const im = ctx.getImageData(0, 0, w, h), d = im.data;
  const rep = {};
  const R = new Float32Array(n), G = new Float32Array(n), B = new Float32Array(n);
  for (let i = 0; i < n; i++) { R[i] = d[i * 4] / 255; G[i] = d[i * 4 + 1] / 255; B[i] = d[i * 4 + 2] / 255; }

  // 1. white balance: Minkowski p=6 "shades of grey", 60% strength, gains 0.85-1.2
  {
    let sr = 0, sg = 0, sb = 0, c = 0;
    for (let i = 0; i < n; i += 3) { const r = R[i], g = G[i], b = B[i]; if (Math.max(r, g, b) > 0.97 || Math.min(r, g, b) < 0.03) continue; sr += r ** 6; sg += g ** 6; sb += b ** 6; c++; }
    if (c > 1000) {
      const er = (sr / c) ** (1 / 6), eg = (sg / c) ** (1 / 6), eb = (sb / c) ** (1 / 6), m = (er + eg + eb) / 3;
      const k = [m / er, m / eg, m / eb].map((v) => clamp(1 + (v - 1) * 0.6, 0.85, 1.2));
      const norm = 1 / (0.299 * k[0] + 0.587 * k[1] + 0.114 * k[2]);
      for (let i = 0; i < n; i++) { R[i] *= k[0] * norm; G[i] *= k[1] * norm; B[i] *= k[2] * norm; }
      rep.wb = k.map((v) => +(v * norm).toFixed(3));
    }
  }
  const Y = new Float32Array(n);
  const lum = () => { for (let i = 0; i < n; i++) Y[i] = 0.299 * R[i] + 0.587 * G[i] + 0.114 * B[i]; };
  lum();
  const pct = (arr, ps) => { const hist = new Uint32Array(1024); for (let i = 0; i < n; i += 2) hist[clamp(Math.floor(arr[i] * 1023), 0, 1023)]++; const tot = Math.ceil(n / 2); return ps.map((p) => { let acc = 0; for (let k = 0; k < 1024; k++) { acc += hist[k]; if (acc >= p * tot) return k / 1023; } return 1; }); };

  // 2. exposure: stretch 0.5th-99.6th percentile, then pull the median towards 0.46
  {
    const [lo, med, hi] = pct(Y, [0.005, 0.5, 0.996]);
    const black = Math.min(lo, 0.06), white = Math.max(hi, 0.8);
    const span = Math.max(0.3, white - black), gain = Math.min(1.6, 0.985 / span);
    const m1 = clamp((med - black) * gain, 0.05, 0.95);
    const gamma = clamp(Math.log(0.46) / Math.log(m1), 0.72, 1.25);
    rep.exposure = { black: +black.toFixed(3), white: +white.toFixed(3), gamma: +gamma.toFixed(3) };
    if (Math.abs(gamma - 1) > 0.02 || black > 0.01 || white < 0.98) {
      for (let i = 0; i < n; i++) {
        const y = Y[i] + 1e-4, y2 = Math.pow(clamp((y - black) * gain, 0, 1), gamma), k = y2 / y;
        R[i] *= k; G[i] *= k; B[i] *= k;
      }
      lum();
    }
  }

  // 3. shadows: local base brightness (large blur), lift where the base is dark
  {
    const r = Math.max(8, Math.round(Math.max(w, h) / 60));
    const base = boxMean(boxMean(Y, w, h, r), w, h, r);
    let dark = 0; for (let i = 0; i < n; i += 4) if (base[i] < 0.22) dark++;
    const amt = clamp((dark / (n / 4)) * 1.6, 0, 0.45);
    rep.shadows = +amt.toFixed(3);
    if (amt > 0.02) for (let i = 0; i < n; i++) {
      const b = base[i], lift = amt * Math.pow(1 - clamp(b / 0.45, 0, 1), 2); // only below ~45% brightness
      const k = 1 + lift * 1.4; R[i] = Math.min(1, R[i] * k); G[i] = Math.min(1, G[i] * k); B[i] = Math.min(1, B[i] * k);
    }
    lum();
  }

  // 4. noise: estimate sigma from the median absolute Laplacian, smooth if noisy
  {
    const lap = new Float32Array(Math.floor(n / 7)); let c = 0;
    for (let y = 1; y < h - 1; y += 2) for (let x = 1; x < w - 1; x += 3) { const i = y * w + x; if (c >= lap.length) break; lap[c++] = Math.abs(4 * Y[i] - Y[i - 1] - Y[i + 1] - Y[i - w] - Y[i + w]); }
    const s = lap.subarray(0, c).sort(), sigma = s[c >> 1] * 1.4826 / Math.sqrt(20);
    rep.noise = +sigma.toFixed(4);
    if (sigma > 0.006) {
      const eps = clamp(sigma * sigma * 6, 2e-5, 0.004), str = clamp((sigma - 0.006) / 0.012, 0.25, 0.85);
      for (const C of [R, G, B]) { const q = guidedFilter(C, C, w, h, 2, eps); for (let i = 0; i < n; i++) C[i] = C[i] + (q[i] - C[i]) * str; }
      lum();
    }
  }

  // 5. sharpen brightness only: unsharp mask, radius ~1.5 px, skips tiny (noise) detail
  {
    const scale = Math.max(w, h) / 2048, amount = 0.45 * clamp(1.2 - scale * 0.2, 0.6, 1);
    const bl = boxMean(boxMean(Y, w, h, 1), w, h, 1);
    for (let i = 0; i < n; i++) {
      let dd = Y[i] - bl[i]; const a = Math.abs(dd); if (a < 0.008) continue; dd = Math.sign(dd) * (a - 0.008);
      const y = Y[i] + 1e-4, k = clamp((y + dd * amount) / y, 0.7, 1.4);
      R[i] *= k; G[i] *= k; B[i] *= k;
    }
    rep.sharpen = +amount.toFixed(2);
  }
  for (let i = 0; i < n; i++) { d[i * 4] = clamp(R[i] * 255 + 0.5, 0, 255); d[i * 4 + 1] = clamp(G[i] * 255 + 0.5, 0, 255); d[i * 4 + 2] = clamp(B[i] * 255 + 0.5, 0, 255); }
  const out = document.createElement('canvas'); out.width = w; out.height = h;
  out.getContext('2d').putImageData(im, 0, 0);
  return { canvas: out, report: rep };
}
/* ============================================================ SAM client */
const SAM = {
  worker: null, ready: false, failed: false, loading: null, seq: 0, pending: new Map(),
  prog: {}, onProgress: null, encoded: false,
  start() {
    if (this.loading) return this.loading;
    try { this.worker = new Worker('sam-worker.js'); }
    catch (e) { this.failed = true; this.loading = Promise.reject(e); this.loading.catch(() => {}); return this.loading; }
    this.worker.onmessage = (e) => {
      const m = e.data;
      if (m.type === 'progress') { this.prog[m.key] = [m.loaded, m.total]; if (this.onProgress) this.onProgress(this.pct()); return; }
      const p = this.pending.get(m.id); if (!p) return; this.pending.delete(m.id);
      m.ok ? p.res(m) : p.rej(new Error(m.error));
    };
    this.worker.onerror = (e) => { this.failed = true; for (const p of this.pending.values()) p.rej(new Error(e.message || 'Worker failed')); this.pending.clear(); };
    this.loading = this.call({ type: 'init' }).then(() => { this.ready = true; }).catch((e) => { this.failed = true; throw e; });
    this.loading.catch(() => {});
    return this.loading;
  },
  reset() {
    try { this.worker && this.worker.terminate(); } catch (e) { /* already gone */ }
    for (const p of this.pending.values()) p.rej(new Error('reset')); this.pending.clear();
    this.worker = null; this.ready = false; this.failed = false; this.loading = null; this.encoded = false; this.prog = {};
  },
  pct() { let l = 0, t = 0; for (const k in this.prog) { l += this.prog[k][0]; t += this.prog[k][1]; } return { loaded: l, total: t, p: t ? l / t : 0 }; },
  call(msg, tr) { const id = ++this.seq; msg.id = id; return new Promise((res, rej) => { this.pending.set(id, { res, rej }); this.worker.postMessage(msg, tr || []); }); },
  async encode() {
    const n = W.w * W.h, d = W.img.data, f = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) { f[i * 3] = d[i * 4]; f[i * 3 + 1] = d[i * 4 + 1]; f[i * 3 + 2] = d[i * 4 + 2]; }
    this.encoded = false;
    const r = await this.call({ type: 'encode', data: f, w: W.w, h: W.h }, [f.buffer]);
    this.encoded = true; return r;
  },
  decode(points, maskInput) { return this.call({ type: 'decode', points, maskInput: maskInput || null }); }
};

/* Hover preview: only the newest request matters. Scrolling steps through
   the candidate sizes SAM offers for the point under the cursor. */
const Hover = {
  busy: false, want: null, last: null, token: 0,
  request(x, y) { this.want = [x, y]; if (!this.busy) this.run(); },
  async run() {
    if (!this.want || !SAM.encoded) return;
    const [x, y] = this.want; this.want = null; this.busy = true; const tok = this.token;
    try {
      const r = await SAM.decode([[x, y, 1]]);
      if (tok === this.token) {
        const order = levelOrder(r);
        this.last = { x, y, r, order, li: Math.max(0, order.indexOf(r.pick)), logits: r.mask };
        this.show();
      }
    } catch (e) { /* ignore transient */ }
    this.busy = false;
    if (this.want) this.run();
  },
  step(d) {
    const h = this.last; if (!h) return false;
    const li = clamp(h.li + d, 0, h.order.length - 1); if (li === h.li) return true;
    h.li = li; h.logits = h.order[li] === h.r.pick ? h.r.mask : upLow(h.r.low, h.order[li]); this.show(); return true;
  },
  show() { const h = this.last; const m = binMask(h.logits); let c = 0; for (let i = 0; i < m.length; i += 4) if (m[i]) c++; UI.setHoverMask({ x: h.x, y: h.y, mask: m, count: c * 4, li: h.li, n: h.order.length }); },
  clear() { this.token++; this.want = null; this.last = null; }
};

/* Auto floor: probe a grid of points across the lower frame, keep the most
   floor-like size at each, then join the pieces that look like the same
   material (floors are often split up by rugs, furniture and reflections). */
async function detectFloor(onStep) {
  const xs = [0.12, 0.37, 0.63, 0.88], ys = [0.96, 0.87, 0.77];
  const cands = []; let done = 0;
  for (const py of ys) for (const px of xs) {
    const r = await SAM.decode([[px * W.w, py * W.h, 1]]);
    let best = null;
    for (const k of [0, 1, 2, 3]) {
      if (r.stab[k] < 0.7 || r.area[k] < 0.008) continue;
      const lg = k === r.pick ? r.mask : upLow(r.low, k), m = binMask(lg), st = maskStats(m);
      if (st.frac > 0.85 || st.cy < 0.45 || st.top < 0.1) continue;
      const sc = r.iou[k] + st.frac * 1.2 + st.bottom * 0.8 + st.wfrac * 0.4;
      if (!best || sc > best.score) best = { p: [px, py], m, st, score: sc, logits: lg };
    }
    if (best) { best.col = meanColor(best.m); cands.push(best); }
    if (onStep) onStep(++done / (xs.length * ys.length));
  }
  if (!cands.length) return null;
  // the floor is the material most probes agree on
  for (const c of cands) c.support = cands.reduce((s, o) => s + (colorDist(c.col, o.col) < 0.1 ? o.st.frac + 0.05 : 0), 0) + c.score * 0.05;
  cands.sort((a, b) => b.support - a.support);
  const base = cands[0], acc = [base], union = base.m.slice();
  // a floor piece lies on the floor: it must not rise above the floor already
  // found in the same columns (that is how upright objects like a cooler or a
  // cabinet, even in the floor's colour, are kept out)
  const onFloor = (c) => {
    const top = new Int32Array(W.w).fill(W.h);
    for (let x = 0; x < W.w; x++) for (let y = 0; y < W.h; y++) if (union[y * W.w + x] > 127) { top[x] = y; break; }
    let ok = 0, n = 0; const tol = 0.03 * W.h;
    for (let i = 0; i < c.m.length; i += 3) {
      if (c.m[i] < 128) continue; const x = i % W.w, y = (i / W.w) | 0; n++;
      if (top[x] < W.h ? y >= top[x] - tol : c.st.bottom > 0.01) ok++;
    }
    return n && ok / n > 0.88;
  };
  for (const c of cands.slice(1)) {
    const same = colorDist(c.col, base.col) < 0.1, cov = coverOf(c.m, union);
    if ((cov > 0.6 || (same && c.st.frac < 0.6)) && (cov > 0.9 || onFloor(c))) { acc.push(c); for (let i = 0; i < union.length; i++) if (c.m[i]) union[i] = 255; }
  }
  const logits = new Float32Array(W.w * W.h).fill(-20);
  for (const c of acc) for (let i = 0; i < logits.length; i++) if (c.logits[i] > logits[i]) logits[i] = c.logits[i];
  if (acc.length > 1) {
    const pts = acc.slice(0, 6).map((c) => [c.p[0] * W.w, c.p[1] * W.h, 1]);
    const r = await SAM.decode(pts);
    for (const k of levelOrder(r).reverse()) {
      const lg = k === r.pick ? r.mask : upLow(r.low, k), m = binMask(lg), st = maskStats(m);
      if (st.top < 0.1 || st.frac > 0.85) continue;
      if (colorDist(meanColor(m), base.col) < 0.12 && coverOf(union, m) > 0.5 && coverOf(m, union) > 0.75) { for (let i = 0; i < logits.length; i++) if (lg[i] > logits[i]) logits[i] = lg[i]; }
      break;
    }
  }
  return logitsToMask(logits, true);
}

/* Auto walls and countertops, once the floor is known.
   Walls: big regions that straddle the horizon (a ceiling sits wholly above
   it, furniture mostly below). Countertops: wide flat bands below the
   horizon with something other than floor directly beneath them (that is
   what keeps rugs and low tables out). */
async function detectSurfaces(floorMask, onStep, opts = {}) {
  const hl = horizonLine(W.cam), hn = Math.hypot(hl[0], hl[1]) || 1;
  const yH = (x) => (Math.abs(hl[1]) > 1e-9 ? -(hl[0] * x + hl[2]) / hl[1] : W.h * 0.45);
  const n = W.w * W.h, taken = new Uint8Array(n);
  if (floorMask) for (let i = 0; i < n; i++) if (floorMask[i] > 127) taken[i] = 255;
  const floorTop = new Int32Array(W.w).fill(-1);
  if (floorMask) for (let x = 0; x < W.w; x++) for (let y = 0; y < W.h; y++) if (floorMask[y * W.w + x] > 127) { floorTop[x] = y; break; }
  const side = (m) => { // share of mask pixels above / below the horizon
    let a = 0, b = 0;
    for (let i = 0; i < n; i += 7) if (m[i] > 127) { const x = i % W.w, y = (i / W.w) | 0; ((hl[0] * x + hl[1] * y + hl[2]) / hn < 0) ? a++ : b++; }
    const t = a + b || 1; return { above: a / t, below: b / t };
  };
  const walls = [], counters = [];
  const wallProbes = [], ctrProbes = [];
  for (const py of [0.14, 0.3, 0.46]) for (const px of [0.06, 0.22, 0.38, 0.62, 0.78, 0.94]) wallProbes.push([px * W.w, py * W.h]);
  if (opts.counters !== false) for (const px of [0.1, 0.26, 0.42, 0.58, 0.74, 0.9]) for (const dy of [0.04, 0.12]) {
    const x = px * W.w, y = yH(x) + dy * W.h; if (y > 0 && y < W.h * 0.95) ctrProbes.push([x, y]);
  }
  const total = wallProbes.length + ctrProbes.length; let done = 0;
  const tick = () => onStep && onStep(++done / total);
  for (const [x, y] of wallProbes) {
    const i = (Math.floor(y) * W.w + Math.floor(x));
    if (taken[i] || (W.cam && (hl[0] * x + hl[1] * y + hl[2]) / hn > W.h * 0.25)) { tick(); continue; }
    let r; try { r = await SAM.decode([[x, y, 1]]); } catch (e) { tick(); continue; }
    let best = null;
    for (const k of [3, 2, 1, 0]) {
      if (r.stab[k] < 0.75 || r.area[k] < 0.02) continue;
      const lg = k === r.pick ? r.mask : upLow(r.low, k), m = binMask(lg), st = maskStats(m);
      if (st.frac < 0.03 || st.frac > 0.7) continue;
      const sd = side(m); if (sd.below < 0.12 || sd.above < 0.2) continue;
      if (floorMask && coverOf(m, floorMask) > 0.15) continue;
      const sc = st.frac + r.iou[k] * 0.2;
      if (!best || sc > best.sc) best = { sc, m, lg };
    }
    if (best && coverOf(best.m, taken) < 0.5) {
      for (let j = 0; j < n; j++) if (taken[j]) best.m[j] = 0; else if (best.m[j]) taken[j] = 255;
      walls.push(logitsToMask(best.lg, true).map((v, j) => (best.m[j] ? v : 0)));
    }
    tick();
  }
  for (const [x, y] of ctrProbes) {
    const i = (Math.floor(y) * W.w + Math.floor(x));
    if (taken[i]) { tick(); continue; }
    let r; try { r = await SAM.decode([[x, y, 1]]); } catch (e) { tick(); continue; }
    let best = null;
    for (const k of [0, 1, 2, 3]) {
      if (r.stab[k] < 0.8 || r.area[k] < 0.003) continue;
      const lg = k === r.pick ? r.mask : upLow(r.low, k), m = binMask(lg), st = maskStats(m);
      if (st.frac < 0.004 || st.frac > 0.14 || st.bottom > 0.01) continue;
      const bw = st.maxX - st.minX + 1, bh = st.maxY - st.minY + 1;
      if (bw / bh < 2.2 || st.area / (bw * bh) < 0.45) continue;
      const sd = side(m); if (sd.below < 0.95) continue;
      if (floorMask && coverOf(m, floorMask) > 0.1) continue;
      // what is right under the band? floor -> rug or table; anything else -> cabinet
      let fl = 0, tot = 0; const hts = [];
      for (let xx = st.minX; xx <= st.maxX; xx += 3) {
        let yb = -1; for (let yy = st.maxY; yy >= st.minY; yy--) if (m[yy * W.w + xx]) { yb = yy; break; }
        if (yb < 0) continue; tot++;
        const yy = Math.min(W.h - 1, yb + Math.round(W.h * 0.02));
        if (floorMask && floorMask[yy * W.w + xx] > 127) fl++;
        const ft = floorTop[xx], yh = yH(xx);
        if (ft > yb + 4 && yb > yh) hts.push(W.cam.hc * (1 - (yb - yh) / (ft - yh)));
      }
      if (!tot || fl / tot > 0.4) continue;
      hts.sort((a, b) => a - b);
      const ht = hts.length > 4 ? clamp(hts[hts.length >> 1], 0.6, 1.2) : 0.9;
      const sc = st.frac + r.iou[k] * 0.05;
      if (!best || sc > best.sc) best = { sc, m, lg, ht };
    }
    if (best && coverOf(best.m, taken) < 0.4) {
      for (let j = 0; j < n; j++) if (taken[j]) best.m[j] = 0; else if (best.m[j]) taken[j] = 255;
      counters.push({ mask: logitsToMask(best.lg, true).map((v, j) => (best.m[j] ? v : 0)), height: best.ht });
    }
    tick();
  }
  return { walls, counters };
}
/* ========================================================= phone relay
   A customer scans the QR code on the computer, takes a photo on the phone,
   and it opens on the computer. Two back ends:
   - server: the small Node server in this folder (POST/GET api/relay/CODE)
   - artifact: the hosted demo's own database and file store
   - ntfy: any static host (Vercel, Netlify, cPanel). The photo goes through
     the free public relay at ntfy.sh (files kept 3 hours, 15 MB max) under a
     random topic only this page and the phone know.                        */
const NTFY = 'https://ntfy.sh/';
const ntfyTopic = (code) => 'casamia-vz-' + code.toLowerCase();
const ARTIFACT_URL = 'https://claude.ai/artifact/5PKgTv7rmZsrZAjHq35gmt';
const Relay = {
  mode: null, _init: null,
  init() {
    if (this._init) return this._init;
    this._init = (async () => {
      try {
        const r = await withTimeout(fetch('api/relay/ping', { cache: 'no-store' }), 2500);
        if (r.ok && (await r.text()).trim() === 'casamia-relay') { this.mode = 'server'; return this.mode; }
      } catch (e) { /* no relay server here */ }
      try {
        if (window.claude && typeof window.claude.use === 'function') {
          const [db, assets] = await Promise.all([window.claude.use('db'), window.claude.use('assets')]);
          if (db && assets) { this.db = db; this.assets = assets; this.mode = 'artifact'; }
        }
      } catch (e) { /* not available in this view */ }
      if (!this.mode && typeof EventSource === 'function' && location.protocol !== 'file:') this.mode = 'ntfy';
      return this.mode;
    })();
    return this._init;
  },
  newCode() { const A = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789'; let s = ''; const r = crypto.getRandomValues(new Uint8Array(6)); for (const b of r) s += A[b % A.length]; return s; },
  link(code) { return (this.mode === 'artifact' ? ARTIFACT_URL : location.origin + location.pathname) + '?m=' + code; },
  /* calls cb(blob) once per photo; returns a stop function */
  watch(code, cb) {
    let stopped = false, seen = 0;
    const take = async (d) => {
      if (stopped || !d || !(d.t > seen)) return; seen = d.t;
      const url = d.url && /^\/_blob\//.test(d.url) ? d.url : d.asset ? '/_blob/' + d.asset : null; if (!url) return;
      try { const b = await (await fetch(url)).blob(); cb(b); } catch (e) { console.warn('[relay] could not fetch photo', e); }
      try { await this.assets.delete(d.asset); } catch (e) { /* not ours to delete */ }
    };
    if (this.mode === 'server') {
      const poll = async () => {
        while (!stopped) {
          try {
            const r = await fetch('api/relay/' + code, { cache: 'no-store' });
            if (r.status === 200) cb(await r.blob());
          } catch (e) { /* retry */ }
          await sleep(1500);
        }
      };
      poll();
      return () => { stopped = true; };
    }
    if (this.mode === 'ntfy') {
      let es = null, retry = 0;
      const open = () => {
        if (stopped) return;
        es = new EventSource(NTFY + ntfyTopic(code) + '/sse');
        es.onmessage = async (ev) => {
          let d; try { d = JSON.parse(ev.data); } catch (e) { return; }
          const url = d && d.attachment && d.attachment.url;
          if (!url || !/^https:\/\/ntfy\.sh\//.test(url) || !(d.time > seen)) return; seen = d.time;
          try { const r = await fetch(url); if (r.ok) cb(await r.blob()); } catch (e) { console.warn('[relay] could not fetch photo', e); }
        };
        es.onerror = () => { if (es.readyState === 2 && !stopped) setTimeout(open, Math.min(30000, 2000 * ++retry)); };
      };
      open();
      return () => { stopped = true; try { es && es.close(); } catch (e) { /* ignore */ } };
    }
    if (this.mode === 'artifact') {
      const ref = this.db.doc('relay/' + code); let unsub = null;
      const val = (s) => (s && typeof s.data === 'function' ? s.data() : s);
      try { unsub = ref.onSnapshot((s) => take(val(s)), () => {}); } catch (e) { unsub = null; }
      const iv = setInterval(async () => { try { take(val(await ref.get())); } catch (e) { /* ignore */ } }, 4000);
      return () => { stopped = true; clearInterval(iv); try { unsub && unsub(); } catch (e) { /* ignore */ } };
    }
    return () => {};
  },
  async send(code, blob) {
    code = code.trim().toUpperCase();
    if (this.mode === 'server') {
      const r = await fetch('api/relay/' + code, { method: 'POST', body: blob, headers: { 'Content-Type': blob.type || 'image/jpeg' } });
      if (!r.ok) throw new Error('upload failed');
      return;
    }
    if (this.mode === 'ntfy') {
      const r = await fetch(NTFY + ntfyTopic(code) + '?filename=room.jpg', { method: 'PUT', body: blob });
      if (!r.ok) throw new Error('upload failed ' + r.status);
      return;
    }
    if (this.mode === 'artifact') {
      const a = await this.assets.upload(blob);
      await this.db.doc('relay/' + code).set({ asset: a.id, url: a.url, t: Date.now() });
      return;
    }
    throw new Error('no relay');
  }
};
/* Shrink a phone photo before sending: 2048 px is plenty for the visualizer. */
async function compressPhoto(file) {
  let src;
  try { src = await createImageBitmap(file, { imageOrientation: 'from-image' }); }
  catch (e) { src = await loadImg(URL.createObjectURL(file)); }
  const w = src.width || src.naturalWidth, h = src.height || src.naturalHeight, k = Math.min(1, 2048 / Math.max(w, h));
  const c = document.createElement('canvas'); c.width = Math.round(w * k); c.height = Math.round(h * k);
  c.getContext('2d').drawImage(src, 0, 0, c.width, c.height);
  return new Promise((res) => c.toBlob((b) => res(b), 'image/jpeg', 0.9));
}

/* ======================================================= local storage */
const Store = {
  get(k, d) { try { const v = localStorage.getItem('casamia.' + k); return v == null ? d : JSON.parse(v); } catch (e) { return d; } },
  set(k, v) { try { localStorage.setItem('casamia.' + k, JSON.stringify(v)); return true; } catch (e) { return false; } }
};
/* Recent rooms: thumbnails in localStorage, full photos in IndexedDB. */
const Rooms = {
  db: null,
  open() {
    if (this._o) return this._o;
    this._o = new Promise((res) => {
      try {
        const rq = indexedDB.open('casamia-rooms', 1);
        rq.onupgradeneeded = () => rq.result.createObjectStore('photos');
        rq.onsuccess = () => { this.db = rq.result; res(this.db); };
        rq.onerror = () => res(null);
      } catch (e) { res(null); }
    });
    return this._o;
  },
  list() { return Store.get('rooms', []); },
  async add(blob, thumb) {
    const db = await this.open(); if (!db) return null;
    const id = 'r' + Date.now().toString(36);
    try { await new Promise((res, rej) => { const tx = db.transaction('photos', 'readwrite'); tx.objectStore('photos').put(blob, id); tx.oncomplete = res; tx.onerror = () => rej(tx.error); }); }
    catch (e) { return null; }
    const l = [{ id, thumb, t: Date.now() }, ...this.list()];
    while (l.length > 8) { const o = l.pop(); this.remove(o.id, true); }
    if (!Store.set('rooms', l)) { this.remove(id, true); return null; }
    return id;
  },
  async get(id) {
    const db = await this.open(); if (!db) return null;
    return new Promise((res) => { try { const rq = db.transaction('photos').objectStore('photos').get(id); rq.onsuccess = () => res(rq.result || null); rq.onerror = () => res(null); } catch (e) { res(null); } });
  },
  async remove(id, keepList) {
    if (!keepList) Store.set('rooms', this.list().filter((r) => r.id !== id));
    const db = await this.open(); if (!db) return;
    try { db.transaction('photos', 'readwrite').objectStore('photos').delete(id); } catch (e) { /* ignore */ }
  }
};
/* ================================================================== app */
const SAMPLES = [
  { id: 'living', name: 'Living room', apply: { Floor: 'marazzi-treverk-oak', 'Back wall': 'mar280' } },
  { id: 'kitchen', name: 'Kitchen', apply: { Floor: 'nb-concrete-grey', 'Back wall': 'nb-white-gloss-20', Countertop: 'compac-unique-calacatta', 'Island top': 'compac-unique-calacatta' } },
  { id: 'bathroom', name: 'Bathroom', apply: { Floor: 'nb-hex-mosaic', 'Back wall': 'por007', 'Left wall': 'por007', 'Right wall': 'por007' } }
];
const KIND = { floor: 'Floor', wall: 'Wall', counter: 'Countertop' };
const ENABLE_COUNTERS = false; // countertop detection is built (detectSurfaces) but switched off for now
const ACTIVE = ENABLE_COUNTERS ? ['floor', 'wall', 'counter'] : ['floor', 'wall'];
const CATS_ON = CATS.filter((c) => ACTIVE.includes(c[0]));
const KINDS = { floor: 'floors', wall: 'walls', counter: 'countertops' };
const GROUTS = [['#f4f2ed', 'White'], ['#c9c5bd', 'Light grey'], ['#cdb99a', 'Beige'], ['#8a857e', 'Mid grey'], ['#55524e', 'Dark grey'], ['#222224', 'Black']];
const PATTERNS = [[0, 'Straight'], [1, 'Brick ½'], [2, 'Offset ⅓'], [3, 'Herringbone']];
const isTouch = () => matchMedia('(pointer: coarse)').matches;

const S = {
  surfaces: [], sel: new Set(), selKind: null, tool: 'select', split: 0.5, source: null, sampleId: null, nextId: 1,
  last: { floor: 'marazzi-gml-calacatta', wall: 'mar280', counter: 'compac-unique-calacatta' }, undo: [], redo: [], outline: [],
  cat: null, tab: 'products', f: { q: '', color: '', finish: '', material: '', brand: '' }, showFilters: false,
  favs: new Set(Store.get('favs', [])), own: [], ownImg: null, ownFinish: 'Matt', zoom: 1, pan: [0, 0], pop: null, reveal: 0, roomId: null
};
const texCache = new Map();
const glCanvas = $('#gl'), ov = $('#ov'), octx = ov.getContext('2d');
let dispW = 0, dispH = 0, dpr = 1, photoCanvas = null;

const allProducts = () => [...S.own, ...PRODUCTS.filter((p) => deptOn(p.dept))];
const byIdAny = (id) => allProducts().find((p) => p.id === id);
const prodOf = (s) => (s && s.productId ? byIdAny(s.productId) : null);
const selected = () => S.surfaces.filter((s) => S.sel.has(s.id));
const selS = () => selected()[0] || null;
const floorS = () => S.surfaces.find((s) => s.kind === 'floor');
const ofKind = (k) => S.surfaces.filter((s) => s.kind === k);
function tileDims(p) { if (p.own) return [p.size[0], p.size[1]]; return p.portrait ? [p.size[0], p.size[1]] : [p.size[1], p.size[0]]; }
function texFor(p) {
  if (texCache.has(p.id)) return texCache.get(p.id);
  const t = p.image ? GL.imageTex(p.image) : GL.bake(p);
  texCache.set(p.id, t);
  if (texCache.size > 10) { const k = texCache.keys().next().value; if (!S.surfaces.some((s) => s.productId === k)) { GL.gl.deleteTexture(texCache.get(k)); texCache.delete(k); } }
  return t;
}
function defaultGroutColor(p) {
  if (p.groutColor) return p.groutColor;
  const c = hex3(p.tex ? p.tex.c[0] : '#bbbbbb'); const l = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
  return l < 0.3 ? '#222224' : l < 0.6 ? '#8a857e' : '#c9c5bd';
}

/* ---------------------------------------------------------------- render */
let raf = 0;
function draw() { if (!raf) raf = requestAnimationFrame(() => { raf = 0; drawNow(); }); }
function drawNow() {
  if (!GL.photo) return;
  const gl = GL.gl; gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.viewport(0, 0, glCanvas.width, glCanvas.height);
  scene(S.tool === 'compare' ? S.split : 0);
  drawOverlay();
}
let dummyTop = null;
function scene(split) {
  const gl = GL.gl;
  for (const s of S.surfaces) { const p = prodOf(s); if (p) texFor(p); }
  gl.disable(gl.BLEND);
  gl.useProgram(GL.pBase.p); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, GL.photo); gl.uniform1i(GL.pBase.u.uPhoto, 0);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
  gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  const P = GL.pTile, u = P.u; gl.useProgram(P.p);
  if (!dummyTop) { dummyTop = {}; GL.topTex(dummyTop, new Float32Array([1])); }
  for (const s of S.surfaces) {
    const p = prodOf(s); if (!p || !s.maskTex || !s.G) continue;
    const t = texFor(p);
    gl.useProgram(P.p);
    const bind = (unit, tex, name) => { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, tex); gl.uniform1i(u[name], unit); };
    bind(0, GL.photo, 'uPhoto'); bind(1, s.maskTex, 'uMask'); bind(2, s.shadeTex || GL.white, 'uShade'); bind(3, t, 'uTex'); bind(4, (s.topTex || dummyTop.topTex), 'uTop');
    const k = 1 / s.scale; const G = M3.mul([k, 0, 0, 0, k, 0, 0, 0, 1], s.G);
    gl.uniformMatrix3fv(u.uG, false, new Float32Array(M3.T(G)));
    gl.uniform2f(u.uWork, W.w, W.h);
    const td = tileDims(p); gl.uniform2f(u.uTile, td[0], td[1]);
    gl.uniform2f(u.uOrig, s.orig[0], s.orig[1]);
    gl.uniform1f(u.uSlab, p.image ? Math.max(...td) : p.slab);
    gl.uniform1f(u.uGrout, s.grout); gl.uniform3fv(u.uGroutCol, hex3(s.groutColor));
    gl.uniform1i(u.uPat, s.pat === 3 && Math.max(...td) / Math.min(...td) < 1.8 ? 0 : s.pat);
    gl.uniform1f(u.uAng, s.ang * Math.PI / 180);
    gl.uniform1f(u.uGloss, p.gloss); gl.uniform1f(u.uLight, s.light); gl.uniform1f(u.uSplit, split);
    gl.uniform1f(u.uHor, s.horizon); gl.uniform1f(u.uRefl, s.refl);
    gl.uniform1f(u.uVar, p.image ? 0 : p.look === 'parquet' ? 0.12 : p.look === 'decor' ? 0.06 : 0.05);
    gl.uniform1f(u.uImg, p.image ? 1 : 0); gl.uniform1f(u.uCont, p.cont ? 1 : 0); gl.uniform1f(u.uFloor, s.kind === 'wall' ? 0 : 1);
    gl.uniform1f(u.uFlip, p.image || p.cont || p.tex.t === 8 ? 0 : 1);
    gl.uniform1f(u.uDepth, s.depth); gl.uniform1f(u.uBright, s.bright);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
  gl.disable(gl.BLEND);
}

/* ---------------------------------------------------------------- overlay */
function toScreen(x, y) { return [x / W.w * dispW, y / W.h * dispH]; }
function edgeCanvas(s) {
  if (s.edge && s.edgeV === s.v) return s.edge;
  const c = s.edge || document.createElement('canvas'); c.width = W.w; c.height = W.h;
  const ctx = c.getContext('2d'), im = ctx.createImageData(W.w, W.h), d = im.data, m = s.mask, w = W.w;
  for (let y = 1; y < W.h - 1; y++) for (let x = 1; x < w - 1; x++) {
    const i = y * w + x; if (m[i] < 128) continue;
    if (m[i - 1] < 128 || m[i + 1] < 128 || m[i - w] < 128 || m[i + w] < 128) { const o = i * 4; d[o] = d[o + 1] = d[o + 2] = 255; d[o + 3] = 255; }
  }
  ctx.putImageData(im, 0, 0); s.edge = c; s.edgeV = s.v; return c;
}
function tintCanvas(mask, rgb, alpha, into, noEdge) {
  const c = into || document.createElement('canvas'); c.width = W.w; c.height = W.h;
  const ctx = c.getContext('2d'), im = ctx.createImageData(W.w, W.h), d = im.data, w = W.w;
  for (let i = 0; i < mask.length; i++) {
    if (mask[i] < 128) continue; const o = i * 4;
    const x = i % w, edge = x === 0 || x === w - 1 || mask[i - 1] < 128 || mask[i + 1] < 128 || mask[i - w] < 128 || mask[i + w] < 128;
    if (edge && !noEdge) { d[o] = d[o + 1] = d[o + 2] = 255; d[o + 3] = 255; } else { d[o] = rgb[0]; d[o + 1] = rgb[1]; d[o + 2] = rgb[2]; d[o + 3] = alpha; }
  }
  ctx.putImageData(im, 0, 0); return c;
}
const tintC = document.createElement('canvas');
const tintFrom = (mask) => tintCanvas(mask, [232, 131, 74], 42, tintC);
const KCOL = { floor: [232, 131, 74], wall: [255, 255, 255], counter: [120, 170, 255] };
let hoverTint = null, hoverSurf = null, pointer = null;
function markerOf(s) {
  if (s.mk && s.mkV === s.v) return s.mk;
  let sx = 0, sy = 0, n = 0; const m = s.mask;
  for (let i = 0; i < m.length; i += 5) if (m[i] > 127) { sx += i % W.w; sy += (i / W.w) | 0; n++; }
  let p = n ? [sx / n, sy / n] : [W.w / 2, W.h / 2];
  // keep the marker on the surface (an L-shaped wall's centroid can be off it)
  if (!n || m[Math.floor(p[1]) * W.w + Math.floor(p[0])] < 128) {
    let best = null, bd = 1e18;
    for (let i = 0; i < m.length; i += 13) if (m[i] > 127) { const x = i % W.w, y = (i / W.w) | 0, dd = (x - p[0]) ** 2 + (y - p[1]) ** 2; if (dd < bd) { bd = dd; best = [x, y]; } }
    if (best) p = best;
  }
  s.mk = p; s.mkV = s.v; return p;
}
const showMarkers = () => S.tool === 'select' && S.selKind && ofKind(S.selKind).length > 1;
function markerAt(sx, sy) {
  if (!showMarkers()) return null;
  for (const s of ofKind(S.selKind)) { const m = toScreen(...markerOf(s)); if (Math.hypot(m[0] - sx, m[1] - sy) < (isTouch() ? 22 : 16)) return s; }
  return null;
}
function drawOverlay() {
  octx.setTransform(dpr, 0, 0, dpr, 0, 0); octx.clearRect(0, 0, dispW, dispH);
  octx.imageSmoothingEnabled = true;
  const z = S.zoom;
  if (S.tool === 'compare') {
    const x = S.split * dispW;
    octx.fillStyle = 'rgba(255,255,255,.95)'; octx.fillRect(x - 1 / z, 0, 2 / z, dispH);
    octx.beginPath(); octx.arc(x, dispH / 2, 18 / z, 0, 7); octx.fill();
    octx.fillStyle = '#1b1b1b'; const a = 6 / z;
    octx.beginPath(); octx.moveTo(x - 9 / z, dispH / 2); octx.lineTo(x - 3 / z, dispH / 2 - a); octx.lineTo(x - 3 / z, dispH / 2 + a); octx.fill();
    octx.beginPath(); octx.moveTo(x + 9 / z, dispH / 2); octx.lineTo(x + 3 / z, dispH / 2 - a); octx.lineTo(x + 3 / z, dispH / 2 + a); octx.fill();
    pill('Before', 12, 12); pill('After', dispW - 12, 12, true);
    return;
  }
  // reveal after the scan: every surface lights up with its label
  if (S.reveal) {
    const t = (performance.now() - S.reveal) / 1700;
    if (t >= 1) S.reveal = 0;
    else {
      const a = t < 0.25 ? t / 0.25 : 1 - (t - 0.25) / 0.75;
      octx.globalAlpha = a;
      for (const s of S.surfaces) { if (!s.rv || s.rvV !== s.v) { s.rv = tintCanvas(s.mask, KCOL[s.kind], 90); s.rvV = s.v; } octx.drawImage(s.rv, 0, 0, dispW, dispH); }
      for (const s of S.surfaces) { const m = toScreen(...markerOf(s)); pill(KIND[s.kind], m[0], m[1], false, true); }
      octx.globalAlpha = 1;
      draw();
      return;
    }
  }
  if (hoverTint && S.tool === 'select') octx.drawImage(hoverTint, 0, 0, dispW, dispH);
  if (S.tool !== 'persp') { octx.globalAlpha = 0.95; for (const s of selected()) if (!prodOf(s)) octx.drawImage(edgeCanvas(s), 0, 0, dispW, dispH); octx.globalAlpha = 1; }
  if (showMarkers()) for (const s of ofKind(S.selKind)) drawMarker(s, S.sel.has(s.id));
  const s = selS();
  if (s && S.tool === 'persp') drawPersp(s);
  if ((S.tool === 'add' || S.tool === 'erase') && pointer) {
    const r = brushR() / W.w * dispW;
    octx.strokeStyle = '#fff'; octx.lineWidth = 1.5 / z; octx.beginPath(); octx.arc(pointer[0], pointer[1], r, 0, 7); octx.stroke();
    octx.strokeStyle = 'rgba(0,0,0,.5)'; octx.lineWidth = 1 / z; octx.beginPath(); octx.arc(pointer[0], pointer[1], r + 1.5 / z, 0, 7); octx.stroke();
  }
  if (S.tool === 'outline' && S.outline.length) {
    const pts = S.outline.map((p) => toScreen(p[0], p[1]));
    octx.fillStyle = 'rgba(232,131,74,.22)'; octx.strokeStyle = '#fff'; octx.lineWidth = 2 / z;
    octx.beginPath(); pts.forEach((p, i) => (i ? octx.lineTo(p[0], p[1]) : octx.moveTo(p[0], p[1])));
    if (pointer) octx.lineTo(pointer[0], pointer[1]);
    octx.closePath(); octx.fill(); octx.stroke();
    pts.forEach((p, i) => { octx.fillStyle = i === 0 ? '#e8834a' : '#fff'; octx.beginPath(); octx.arc(p[0], p[1], (i === 0 ? 7 : 5) / z, 0, 7); octx.fill(); });
  }
}
function drawMarker(s, on) {
  const [x, y] = toScreen(...markerOf(s)), z = S.zoom, r = 13 / z;
  octx.save(); octx.shadowColor = 'rgba(0,0,0,.35)'; octx.shadowBlur = 8 / z;
  octx.fillStyle = on ? '#e8834a' : 'rgba(255,255,255,.92)'; octx.beginPath(); octx.arc(x, y, r, 0, 7); octx.fill(); octx.restore();
  octx.lineWidth = 2 / z; octx.strokeStyle = '#fff'; octx.beginPath(); octx.arc(x, y, r, 0, 7); octx.stroke();
  if (on) { octx.strokeStyle = '#fff'; octx.lineWidth = 2.4 / z; octx.lineCap = 'round'; octx.lineJoin = 'round'; octx.beginPath(); octx.moveTo(x - 5.5 / z, y + 0.5 / z); octx.lineTo(x - 1.5 / z, y + 4.5 / z); octx.lineTo(x + 6 / z, y - 4 / z); octx.stroke(); }
  else { octx.strokeStyle = '#8a857e'; octx.lineWidth = 1.5 / z; octx.beginPath(); octx.arc(x, y, r - 4 / z, 0, 7); octx.stroke(); }
}
function pill(t, x, y, right, center) {
  const z = S.zoom;
  octx.save(); octx.setTransform(dpr / z, 0, 0, dpr / z, 0, 0); x *= z; y *= z;
  octx.font = '500 11px Jost,Arial,sans-serif'; const label = t.toUpperCase(); const w = octx.measureText(label).width * 1.16 + 20;
  const X = center ? x - w / 2 : right ? x - w : x, Y = center ? y - 13 : y;
  octx.fillStyle = 'rgba(255,255,255,.96)'; octx.shadowColor = 'rgba(0,0,0,.2)'; octx.shadowBlur = 10;
  octx.fillRect(X, Y, w, 26); octx.shadowBlur = 0;
  octx.fillStyle = '#1b1b1b'; let cx = X + 10;
  for (const ch of label) { octx.fillText(ch, cx, Y + 17); cx += octx.measureText(ch).width * 1.16 + 0.2; }
  octx.restore();
}
function drawPersp(s) {
  if (!s.hq) s.hq = handleQuad(s);
  octx.globalAlpha = 0.5; octx.drawImage(edgeCanvas(s), 0, 0, dispW, dispH); octx.globalAlpha = 1;
  const hq = s.hq; if (!hq) return; const z = S.zoom;
  const [u0, v0, u1, v1] = hq.rect, N = 6;
  octx.strokeStyle = 'rgba(255,255,255,.55)'; octx.lineWidth = 1 / z;
  octx.beginPath();
  for (let i = 1; i < N; i++) {
    const u = lerp(u0, u1, i / N), v = lerp(v0, v1, i / N);
    const a = M3.ap(s.H, u, v0), b = M3.ap(s.H, u, v1), c = M3.ap(s.H, u0, v), d = M3.ap(s.H, u1, v);
    const A = toScreen(a[0], a[1]), B = toScreen(b[0], b[1]), C = toScreen(c[0], c[1]), D = toScreen(d[0], d[1]);
    octx.moveTo(A[0], A[1]); octx.lineTo(B[0], B[1]); octx.moveTo(C[0], C[1]); octx.lineTo(D[0], D[1]);
  }
  octx.stroke();
  const q = hq.quad.map((p) => toScreen(p[0], p[1]));
  octx.strokeStyle = '#e8834a'; octx.lineWidth = 2.5 / z; octx.beginPath(); q.forEach((p, i) => (i ? octx.lineTo(p[0], p[1]) : octx.moveTo(p[0], p[1]))); octx.closePath(); octx.stroke();
  q.forEach((p) => { octx.fillStyle = '#fff'; octx.beginPath(); octx.arc(p[0], p[1], 9 / z, 0, 7); octx.fill(); octx.strokeStyle = '#c8693f'; octx.lineWidth = 3 / z; octx.stroke(); });
}

/* ---------------------------------------------------------------- layout + zoom */
function layout() {
  const st = $('#stage'); if (!st.clientWidth) return; const cs = getComputedStyle(st);
  const aw = st.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
  const ah = st.clientHeight - parseFloat(cs.paddingTop) - parseFloat(cs.paddingBottom);
  if (!W.w || aw <= 0 || ah <= 0) return;
  const k = Math.min(aw / W.w, ah / W.h);
  dispW = Math.max(1, Math.floor(W.w * k)); dispH = Math.max(1, Math.floor(W.h * k));
  dpr = Math.min(2, window.devicePixelRatio || 1) * Math.min(2, S.zoom);
  const view = $('#view'); view.style.width = dispW + 'px'; view.style.height = dispH + 'px';
  glCanvas.style.width = dispW + 'px'; glCanvas.style.height = dispH + 'px';
  glCanvas.width = Math.round(dispW * dpr); glCanvas.height = Math.round(dispH * dpr);
  ov.width = Math.round(dispW * dpr); ov.height = Math.round(dispH * dpr);
  applyZoom(); drawNow();
}
function applyZoom() {
  const z = S.zoom, mx = dispW * (z - 1) / 2, my = dispH * (z - 1) / 2;
  S.pan[0] = clamp(S.pan[0], -mx, mx); S.pan[1] = clamp(S.pan[1], -my, my);
  $('#view').style.transform = z === 1 ? '' : `translate(${-dispW * (z - 1) / 2 + S.pan[0]}px,${-dispH * (z - 1) / 2 + S.pan[1]}px) scale(${z})`;
  $('#zoomPct').textContent = Math.round(z * 100) + '%';
  $('#stage').style.overflow = 'hidden';
}
function setZoom(z) { const was = S.zoom; S.zoom = clamp(Math.round(z * 4) / 4, 1, 4); if (S.zoom === 1) S.pan = [0, 0]; if (was !== S.zoom) layout(); }

/* ---------------------------------------------------------------- photo */
let photoOrig = null;
function setPhoto(src, sw, sh, enhance) {
  const ds = Math.min(1, 2048 / Math.max(sw, sh));
  const base = document.createElement('canvas'); base.width = Math.round(sw * ds); base.height = Math.round(sh * ds);
  const bctx = base.getContext('2d', { willReadFrequently: true }); bctx.imageSmoothingQuality = 'high'; bctx.drawImage(src, 0, 0, base.width, base.height);
  photoOrig = null; S.enhanced = false; S.enhanceReport = null;
  if (enhance) {
    try { const r = enhancePhoto(base); photoCanvas = r.canvas; photoOrig = base; S.enhanced = true; S.enhanceReport = r.report; console.info('[visualizer] photo enhanced', r.report); }
    catch (e) { console.warn('[visualizer] enhancement skipped', e); photoCanvas = base; }
  } else photoCanvas = base;
  { // full-size brightness, for snapping surface edges at full resolution
    const hw = photoCanvas.width, hh = photoCanvas.height, dd = photoCanvas.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, hw, hh).data, gray = new Float32Array(hw * hh);
    for (let i = 0; i < gray.length; i++) gray[i] = (0.299 * dd[i * 4] + 0.587 * dd[i * 4 + 1] + 0.114 * dd[i * 4 + 2]) / 255;
    W.hi = { w: hw, h: hh, gray };
  }
  const ws = Math.min(1, 1024 / Math.max(sw, sh));
  W.w = Math.round(sw * ws); W.h = Math.round(sh * ws);
  const wc = document.createElement('canvas'); wc.width = W.w; wc.height = W.h;
  const wctx = wc.getContext('2d', { willReadFrequently: true }); wctx.imageSmoothingQuality = 'high'; wctx.drawImage(photoCanvas, 0, 0, W.w, W.h);
  W.img = wctx.getImageData(0, 0, W.w, W.h);
  const d = W.img.data, n = W.w * W.h; W.gray = new Float32Array(n);
  for (let i = 0; i < n; i++) W.gray[i] = (0.299 * d[i * 4] + 0.587 * d[i * 4 + 1] + 0.114 * d[i * 4 + 2]) / 255;
  const hw = Math.ceil(W.w / 2), hh = Math.ceil(W.h / 2), lin = new Float32Array(hw * hh * 3);
  const L = new Float32Array(256); for (let i = 0; i < 256; i++) L[i] = Math.pow(i / 255, 2.2);
  for (let y = 0; y < hh; y++) for (let x = 0; x < hw; x++) {
    let r = 0, g = 0, b = 0, c = 0;
    for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) { const xx = x * 2 + dx, yy = y * 2 + dy; if (xx >= W.w || yy >= W.h) continue; const o = (yy * W.w + xx) * 4; r += L[d[o]]; g += L[d[o + 1]]; b += L[d[o + 2]]; c++; }
    const o = (y * hw + x) * 3; lin[o] = r / c; lin[o + 1] = g / c; lin[o + 2] = b / c;
  }
  W.half = { w: hw, h: hh, lin };
  GL.photoTex(photoCanvas); S.showOrig = false; updEnhanceUi();
  for (const s of S.surfaces) GL.freeSurface(s);
  S.surfaces = []; S.sel = new Set(); S.selKind = null; S.undo = []; S.redo = []; S.outline = []; S.nextId = 1; S.zoom = 1; S.pan = [0, 0]; S.reveal = 0;
  hoverTint = null; hoverSurf = null; Hover.clear(); SAM.encoded = false; Guide.hide(); closePop();
  layout();
}

/* ---------------------------------------------------------------- surfaces */
function newSurface(kind, mask, H, name) {
  const s = { id: S.nextId++, kind, name: name || '', mask, H, G: null, productId: null, pat: 0, ang: 0, grout: 0.2, groutColor: '#c9c5bd', depth: 0.5, bright: 1, scale: 1, light: 0.92, detail: 0.35, refl: 1, orig: [0, 0], v: 1, area: 0, height: 0.9 };
  if (!s.name) { const n = ofKind(kind).length + 1; s.name = kind === 'floor' ? (n > 1 ? 'Floor ' + n : 'Floor') : KIND[kind] + ' ' + n; }
  S.surfaces.push(s); refreshSurface(s); return s;
}
function fixSign(s) {
  const G = M3.inv(s.H); if (!G) return;
  let pos = 0, neg = 0;
  for (let i = 0; i < s.mask.length; i += 97) if (s.mask[i] > 127) { const x = i % W.w, y = (i / W.w) | 0; (G[6] * x + G[7] * y + G[8] > 0) ? pos++ : neg++; }
  if (neg > pos) s.H = s.H.map((v) => -v);
}
function refreshSurface(s, light) {
  s.v++; s.hq = null; fixSign(s); s.maskHi = null;
  GL.maskTex(s); scheduleHi();
  if (!light) { computeShade(s); if (s.kind !== 'wall') computeTop(s); }
  surfaceStats(s);
}
let hiTimer = 0;
function scheduleHi() {
  clearTimeout(hiTimer);
  hiTimer = setTimeout(() => {
    if (!S.surfaces.length || drag) return;
    try { hiResMasks(S.surfaces); for (const s of S.surfaces) GL.maskTex(s); draw(); }
    catch (e) { console.warn('[visualizer] full-size edges skipped', e); }
  }, 350);
}
function toggleOriginal(on) {
  if (!photoOrig) return;
  S.showOrig = on == null ? !S.showOrig : on;
  GL.photoTex(S.showOrig ? photoOrig : photoCanvas); updEnhanceUi(); draw();
}
function updEnhanceUi() {
  const b = $('#enhBtn'); if (!b) return;
  b.hidden = !photoOrig; b.classList.toggle('on', !!photoOrig && !S.showOrig);
  b.querySelector('span').textContent = S.showOrig ? 'Original photo' : 'Enhanced';
}
function exclusive(mask, except) {
  for (const o of S.surfaces) { if (o === except) continue; const m = o.mask; for (let i = 0; i < mask.length; i++) if (m[i] > 127) mask[i] = 0; }
  return mask;
}
function setProduct(s, p, silent) {
  const prev = prodOf(s);
  s.productId = p.id;
  s.grout = p.grout ?? (p.size[0] <= 30 ? 0.25 : 0.2);
  s.groutColor = defaultGroutColor(p);
  const td = tileDims(p);
  if (p.pat != null && (!prev || prev.id !== p.id)) s.pat = p.pat;
  else if (p.look !== 'parquet' && prev && prev.look === 'parquet' && s.pat !== 0) s.pat = 0;
  if (s.pat === 3 && Math.max(...td) / Math.min(...td) < 1.8) s.pat = 0;
  S.last[s.kind] = p.id;
  if (!silent && !p.own && !p.use.includes(s.kind)) toast(`${p.name} is sold for ${p.use.map((u) => KINDS[u]).join(' and ')}. Shown here so you can compare.`);
}
function geomFor(kind, mask, height) {
  if (!W.cam) W.cam = estimateCamera(detectSegments(W.gray, W.w, W.h), W.w, W.h);
  if (kind === 'floor') {
    let H = floorH(W.cam);
    if (!planeOK(H, mask) && S.source === 'photo') { W.cam = fitPitchToFloor(W.cam, mask); H = floorH(W.cam); }
    return H;
  }
  if (kind === 'counter') { const H = counterH(W.cam, height || 0.9); return planeOK(H, mask) ? H : floorH(W.cam); }
  let H = null;
  try { H = wallGeometry(mask, W.cam, floorS()?.mask); } catch (e) { H = null; }
  if (!planeOK(H, mask)) H = wallFacing(mask, W.cam);
  return H;
}
function addRegion(mask, opts = {}) {
  exclusive(mask);
  let st = maskStats(mask);
  if (st.area < W.w * W.h * 0.004 && opts.lv) {
    const lv = opts.lv;
    for (let li = lv.li + 1; li < lv.order.length && st.area < W.w * W.h * 0.004; li++) {
      const k = lv.order[li]; mask = exclusive(logitsToMask(k === lv.pick ? lv.mask : upLow(lv.low, k), true)); st = maskStats(mask); lv.li = li;
    }
  }
  if (st.area < W.w * W.h * 0.001) return null;
  let kind = opts.kind;
  if (!kind) kind = !floorS() && st.bottom > 0.12 && st.cy > 0.55 ? 'floor' : (st.cy > 0.6 && st.bottom > 0.3 ? 'floor' : 'wall');
  pushUndo();
  const created = [];
  if (kind === 'floor') {
    if (!floorS() && S.source === 'photo') W.cam = fitPitchToFloor(W.cam, mask);
    created.push(newSurface('floor', mask, geomFor('floor', mask)));
  } else if (kind === 'counter') {
    created.push(newSurface('counter', mask, geomFor('counter', mask)));
  } else {
    const parts = S.source === 'photo' ? splitWallMask(mask, W.cam) : [mask];
    for (const m of parts) created.push(newSurface('wall', m, geomFor('wall', m)));
  }
  if (opts.apply !== false) for (const s of created) { const p = byIdAny(S.last[kind]); if (p) setProduct(s, p, true); }
  if (created.length === 1 && opts.lv) created[0].lv = { ...opts.lv };
  setSelection(kind, created.map((s) => s.id));
  if (created.length > 1) toast(`Found ${created.length} walls at the corners. Each one gets its own perspective.`);
  return created[0];
}

/* ---------------------------------------------------------------- selection */
function setSelection(kind, ids) {
  hoverTint = null; hoverSurf = null; S.selKind = kind; S.sel = new Set(ids || []);
  if (kind && S.cat !== kind) { S.cat = kind; S.tab = 'products'; renderSide(); }
  else renderCatalogState();
  closePop(); renderBar(); renderSelBar(); draw();
}
function selectAllOf(kind) { setSelection(kind, ofKind(kind).map((s) => s.id)); }
function toggleSel(s) {
  if (S.selKind !== s.kind) { setSelection(s.kind, [s.id]); return; }
  hoverTint = null; hoverSurf = null;
  const n = new Set(S.sel); n.has(s.id) ? n.delete(s.id) : n.add(s.id);
  S.sel = n; renderCatalogState(); closePop(); renderBar(); renderSelBar(); draw();
}
function renderSelBar() {
  const k = S.selKind, all = k ? ofKind(k) : [];
  const show = S.tool === 'select' && k && all.length > 1 && !Guide.step;
  $('#selbar').hidden = !show; $('#hint').style.visibility = show || Guide.step ? 'hidden' : '';
  if (!show) return;
  const narrow = innerWidth < 560;
  $('#selTxt').textContent = narrow ? `${S.sel.size}/${all.length} ${KINDS[k]}` : `${S.sel.size} of ${all.length} ${KINDS[k]} selected`;
  $('#selAll').textContent = narrow ? 'All' : 'Select all'; $('#selNone').textContent = narrow ? 'None' : 'Deselect all';
  $('#selAll').disabled = S.sel.size === all.length; $('#selNone').disabled = !S.sel.size;
}
function removeSurface(s) {
  pushUndo(); GL.freeSurface(s); S.surfaces = S.surfaces.filter((x) => x !== s); S.sel.delete(s.id);
  if (!S.sel.size && !ofKind(S.selKind).length) S.selKind = null;
  renderAll();
}
function renderAll() { renderSide(); renderBar(); renderSelBar(); setHint(); draw(); }

/* ---------------------------------------------------------------- undo */
function snap() {
  return { sel: [...S.sel], selKind: S.selKind, nextId: S.nextId, list: S.surfaces.map((s) => ({ ...s, mask: s.mask.slice(), H: s.H.slice(), orig: s.orig.slice(), maskTex: null, shadeTex: null, topTex: null, edge: null, rv: null, hq: null })) };
}
function pushUndo() { S.undo.push(snap()); if (S.undo.length > 30) S.undo.shift(); S.redo = []; updUndo(); }
function restore(st) {
  for (const s of S.surfaces) GL.freeSurface(s);
  S.surfaces = st.list.map((s) => ({ ...s, mask: s.mask.slice(), H: s.H.slice(), orig: s.orig.slice() }));
  S.sel = new Set(st.sel); S.selKind = st.selKind; S.nextId = st.nextId;
  for (const s of S.surfaces) refreshSurface(s);
  renderAll(); updUndo();
}
function undo() { if (!S.undo.length) return; S.redo.push(snap()); restore(S.undo.pop()); }
function redo() { if (!S.redo.length) return; S.undo.push(snap()); restore(S.redo.pop()); }
function updUndo() { const u = $('[data-m=undo]'), r = $('[data-m=redo]'); if (u) u.disabled = !S.undo.length; if (r) r.disabled = !S.redo.length; }

/* ---------------------------------------------------------------- loader / scan / toast */
function loader(title, text, pct) {
  const l = $('#loader');
  if (title === false) { l.classList.remove('show'); return; }
  l.classList.add('show'); $('#loadT').textContent = title; $('#loadP').textContent = text || '';
  const ring = $('#ring'), fg = $('#ringFg');
  ring.classList.toggle('indet', pct == null);
  fg.style.strokeDashoffset = pct == null ? 276.5 * 0.72 : 276.5 * (1 - clamp(pct, 0, 1));
  $('#ringPct').textContent = pct == null ? '' : Math.round(pct * 100) + '%';
}
function scan(on, text) {
  $('#scan').classList.toggle('show', !!on); $('#scanLbl').hidden = !on;
  if (text) $('#scanTxt').textContent = text;
}
function revealSurfaces() { if (!S.surfaces.length) return; S.reveal = performance.now(); draw(); }
let toastT = 0;
function toast(msg, ms = 3600) { const t = $('#toast'); t.textContent = msg; t.classList.add('show'); clearTimeout(toastT); toastT = setTimeout(() => t.classList.remove('show'), ms); }

/* ---------------------------------------------------------------- screens */
let relayStop = null;
function showLanding() {
  $('#app').hidden = true; $('#landing').hidden = false; window.scrollTo(0, 0); closeModals(); closePop(); $('#menu').classList.remove('show');
  renderMyRooms(); startRelay();
  if (!SAM.loading) setTimeout(() => SAM.start(), 400);
}
function showApp() {
  $('#landing').hidden = true; $('#app').hidden = false; window.scrollTo(0, 0);
  if (relayStop) { relayStop(); relayStop = null; }
  requestAnimationFrame(layout);
}
async function startRelay() {
  const box = $('#qrBox');
  const mode = await Relay.init();
  if ($('#landing').hidden) return;
  if (!mode) {
    $('#qr').innerHTML = '<svg class="i" viewBox="0 0 24 24" style="width:40px;height:40px;color:#b8b2ab"><rect x="7" y="2" width="10" height="20" rx="2"/><path d="M11 18h2"/></svg>';
    $('#qrCode').textContent = ''; $('#qrStatus').innerHTML = '<span>Phone upload switches on when the page runs on Casamia’s server.</span>';
    return;
  }
  if (relayStop) return;
  const code = Relay.newCode(), link = Relay.link(code);
  try {
    const q = qrcode(0, 'M'); q.addData(link); q.make();
    $('#qr').innerHTML = q.createSvgTag({ cellSize: 4, margin: 0, scalable: true });
  } catch (e) { $('#qr').textContent = ''; }
  $('#qrCode').textContent = code; box.title = link;
  $('#qrStatus').innerHTML = `<span class="pulse"></span><span>Waiting for your phone… or open this page on it and enter the code</span>`;
  relayStop = Relay.watch(code, (blob) => { toast('Photo received from your phone.'); loadPhotoFile(blob); });
}
function renderMyRooms() {
  const l = Rooms.list(); $('#myRooms').hidden = !l.length;
  const g = $('#myRoomsGrid'); g.textContent = '';
  for (const r of l) {
    const b = document.createElement('div'); b.className = 'room'; b.setAttribute('role', 'button'); b.tabIndex = 0;
    const im = document.createElement('img'); im.src = r.thumb; im.alt = '';
    const sp = document.createElement('span'); sp.textContent = new Date(r.t).toLocaleDateString('en-GB', { day: 'numeric', month: 'short' }) + ' · ' + new Date(r.t).toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit' });
    const del = document.createElement('button'); del.className = 'del'; del.type = 'button'; del.setAttribute('aria-label', 'Remove this room');
    del.innerHTML = '<svg class="i" viewBox="0 0 24 24" style="width:15px;height:15px"><path d="M6 6l12 12M18 6 6 18"/></svg>';
    del.addEventListener('click', (e) => { e.stopPropagation(); Rooms.remove(r.id); renderMyRooms(); });
    const open = async () => { const blob = await Rooms.get(r.id); if (blob) loadPhotoFile(blob, { saved: r.id }); else { Rooms.remove(r.id); renderMyRooms(); toast('That photo is no longer stored on this device.'); } };
    b.addEventListener('click', open); b.addEventListener('keydown', (e) => { if (e.key === 'Enter') open(); });
    b.append(im, sp, del); g.append(b);
  }
}

/* ---------------------------------------------------------------- loading */
async function loadSample(id) {
  const def = SAMPLES.find((s) => s.id === id);
  showApp(); loader('Opening the ' + def.name.toLowerCase(), 'Laying out the demo room', null);
  try {
    const [meta, img, mimg] = await Promise.all([
      fetch(`rooms/${id}.json`).then((r) => r.json()), loadImg(`rooms/${id}.jpg`), loadImg(`rooms/${id}-mask.png`)
    ]);
    S.source = 'sample'; S.sampleId = id; W.cam = null; ++photoToken;
    setPhoto(img, img.naturalWidth, img.naturalHeight);
    loader(false); scan(true, ENABLE_COUNTERS ? 'Scanning floors, walls and countertops' : 'Scanning floors and walls'); await sleep(1100);
    const mc = document.createElement('canvas'); mc.width = meta.w; mc.height = meta.h;
    const mx = mc.getContext('2d', { willReadFrequently: true }); mx.drawImage(mimg, 0, 0);
    const lab = mx.getImageData(0, 0, meta.w, meta.h).data;
    const sx = W.w / meta.w, sy = W.h / meta.h;
    for (const sf of meta.surfaces) {
      if (!ACTIVE.includes(sf.kind)) continue;
      let m = new Float32Array(W.w * W.h);
      for (let y = 0; y < W.h; y++) for (let x = 0; x < W.w; x++) {
        const X = Math.min(meta.w - 1, Math.floor((x + 0.5) / sx)), Y = Math.min(meta.h - 1, Math.floor((y + 0.5) / sy));
        if (lab[(Y * meta.w + X) * 4] === sf.label) m[y * W.w + x] = 1;
      }
      m = blur(m, W.w, W.h, 1, 1);
      const u8 = new Uint8Array(m.length); for (let i = 0; i < m.length; i++) u8[i] = Math.round(m[i] * 255);
      const H = M3.mul(M3.scale(sx, sy), sf.H);
      const s = newSurface(sf.kind, u8, H, sf.name); s.H0 = H.slice();
      const pid = def.apply[sf.name]; if (pid) setProduct(s, byId(pid), true);
    }
    S.undo = []; updUndo();
    scan(false); revealSurfaces();
    setSelection(null, []); S.cat = null; renderAll();
  } catch (e) { console.warn('[visualizer] demo room skipped', e); loader(false); scan(false); }
}
function loadImg(src) { return new Promise((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = rej; i.src = src; }); }

async function loadPhotoFile(file, opts = {}) {
  const bad = () => { showLanding(); $('#startNote').hidden = false; };
  if (!file || (file.type && !/^image\//.test(file.type))) { bad(); return; }
  closeModals(); showApp();
  loader('Loading your room', 'Preparing the photo', null);
  let src, w, h;
  try { src = await createImageBitmap(file, { imageOrientation: 'from-image' }); w = src.width; h = src.height; }
  catch (e) { try { const url = URL.createObjectURL(file); src = await loadImg(url); w = src.naturalWidth; h = src.naturalHeight; } catch (e2) { loader(false); bad(); return; } }
  $('#startNote').hidden = true;
  S.source = 'photo'; S.sampleId = null; S.cat = null; S.tab = 'products';
  loader('Enhancing your photo', 'Balancing light, colour and sharpness', null); await nextFrame(); await sleep(30);
  setPhoto(src, w, h, true);
  renderAll();
  if (!opts.saved) saveRoom(file, src, w, h);
  await analyse();
}
async function saveRoom(file, src, w, h) {
  try {
    const c = document.createElement('canvas'), k = 360 / Math.max(w, h); c.width = Math.round(w * k); c.height = Math.round(h * k);
    c.getContext('2d').drawImage(src, 0, 0, c.width, c.height);
    const blob = file.size > 3e6 ? await new Promise((r) => { const b = document.createElement('canvas'); const kk = Math.min(1, 2048 / Math.max(w, h)); b.width = Math.round(w * kk); b.height = Math.round(h * kk); b.getContext('2d').drawImage(src, 0, 0, b.width, b.height); b.toBlob(r, 'image/jpeg', 0.9); }) : file;
    await Rooms.add(blob, c.toDataURL('image/jpeg', 0.72));
  } catch (e) { /* storage is a convenience only */ }
}
const withTimeout = (p, ms) => Promise.race([p, new Promise((_, rej) => setTimeout(() => rej(new Error('timeout')), ms))]);
const waitFor = (fn, ms) => new Promise((res) => { const t0 = performance.now(); const tick = () => (fn() || performance.now() - t0 > ms ? res() : setTimeout(tick, 150)); tick(); });
let photoToken = 0;
async function retryAiInBackground(tok) {
  try {
    if (SAM.failed) SAM.reset();
    await SAM.start();
    if (tok === photoToken && !SAM.encoded) await SAM.encode();
  } catch (e) { console.warn('[visualizer] room AI unavailable, using colour matching', e); }
}
async function analyse() {
  const tok = ++photoToken;
  Guide.hide();
  loader('Loading your room', 'Measuring perspective from the lines in the room', null); await nextFrame(); await sleep(30);
  try { W.cam = estimateCamera(detectSegments(W.gray, W.w, W.h), W.w, W.h); }
  catch (e) { W.cam = camFromVertical(0.71 * Math.max(W.w, W.h), W.w / 2, W.h / 2, [0, Math.cos(0.07), Math.sin(0.07)]); }
  let floor = null, conf = 0, found = { walls: [], counters: [] };
  try {
    if (!SAM.ready) {
      SAM.onProgress = (pr) => { if (tok === photoToken) loader('Preparing the room scanner', `First visit only · ${fmt(pr.loaded / 1048576, 0)} of ${fmt(Math.max(pr.total, 1) / 1048576, 0)} MB`, pr.p); };
      loader('Preparing the room scanner', 'First visit only, about 55 MB', SAM.pct().p);
      await withTimeout(SAM.start(), 150000);
    }
    loader('Loading your room', 'Reading the surfaces in your photo', null);
    await nextFrame();
    await withTimeout(SAM.encode(), 90000);
    if (tok !== photoToken) return;
    loader(false); scan(true, 'Scanning floors');
    const fm = await withTimeout(detectFloor((p) => scan(true, `Scanning floors · ${Math.round(p * 100)}%`)), 90000);
    if (fm) { const st = maskStats(fm); conf = st.frac >= 0.08 && st.bottom >= 0.3 && st.wfrac >= 0.5 ? 2 : st.frac >= 0.02 && st.bottom >= 0.05 && st.cy > 0.5 ? 1 : 0; if (conf) floor = fm; }
    if (floor) { exclusive(floor); try { W.cam = fitPitchToFloor(W.cam, floor); } catch (e) { /* keep */ } }
    if (tok !== photoToken) return;
    found = await withTimeout(detectSurfaces(floor, (p) => scan(true, !ENABLE_COUNTERS || p < 0.6 ? `Scanning walls · ${Math.round((ENABLE_COUNTERS ? p / 0.6 : p) * 100)}%` : `Scanning countertops · ${Math.round((p - 0.6) / 0.4 * 100)}%`), { counters: ENABLE_COUNTERS }), 120000);
  } catch (e) {
    console.warn('[visualizer] automatic detection skipped', e);
    if (!SAM.encoded) retryAiInBackground(tok);
  }
  if (tok !== photoToken) return;
  loader(false); scan(false);
  if (floor) newSurface('floor', floor, geomFor('floor', floor));
  for (const wm of found.walls) {
    exclusive(wm); if (maskStats(wm).frac < 0.02) continue;
    const parts = splitWallMask(wm, W.cam);
    for (const m of parts) if (maskStats(m).frac > 0.01) newSurface('wall', m, geomFor('wall', m));
  }
  for (const c of found.counters) {
    exclusive(c.mask); if (maskStats(c.mask).frac < 0.003) continue;
    const s = newSurface('counter', c.mask, geomFor('counter', c.mask, c.height)); s.height = c.height;
  }
  S.undo = []; updUndo();
  revealSurfaces();
  const n = S.surfaces.length;
  if (!floor) Guide.show('tapFloor');
  else if (conf === 1) { setSelection('floor', [floorS().id]); Guide.show('confirmFloor'); }
  else toast(`Found ${[['floor', floorS() ? 1 : 0], ['wall', ofKind('wall').length], ['counter', ofKind('counter').length]].filter((x) => ACTIVE.includes(x[0])).filter((x) => x[1]).map(([k, c]) => c + ' ' + (c > 1 ? KINDS[k] : KIND[k].toLowerCase())).join(', ')}. Click one to choose a product.`, 5200);
  if (!n) Guide.show('tapFloor');
  renderAll();
}

/* ---------------------------------------------------------------- guide */
const Guide = {
  step: null,
  show(step) {
    const tap = isTouch() ? 'Tap' : 'Click';
    const D = {
      tapFloor: { t: `${tap} your floor`, p: `${tap} the floor or a wall in your photo and we'll mark it.`, tool: 'select',
        b: [['Draw it instead', () => Guide.show('drawFloor')], ['Close', () => Guide.hide()]] },
      drawFloor: { t: 'Mark the area', p: `${tap} around its edge. ${tap} the first point again to finish.`, tool: 'outline',
        b: [['Done', () => finishOutline(false), true], ['Start over', () => { S.outline = []; draw(); }]] },
      confirmFloor: { t: 'Is this your floor?', p: 'Check the outlined area in your photo.', tool: 'select',
        b: [['Looks right', () => { Guide.hide(); }, true], ['Fix it', () => Guide.fixFloor()]] }
    }[step];
    if (!D) return;
    this.step = step;
    $('#coachT').textContent = D.t; $('#coachP').textContent = D.p;
    const box = $('#coachB'); box.textContent = '';
    for (const [label, fn, primary] of D.b) { const b = document.createElement('button'); b.className = 'btn sm' + (primary ? ' solid' : ''); b.type = 'button'; b.textContent = label; b.addEventListener('click', fn); box.append(b); }
    if (D.tool && S.tool !== D.tool) setTool(D.tool, true);
    $('#coach').classList.add('show'); renderSelBar(); setHint();
  },
  hide() { if (!this.step) return; this.step = null; $('#coach').classList.remove('show'); renderSelBar(); setHint(); },
  fixFloor() {
    const f = floorS();
    if (f) { pushUndo(); GL.freeSurface(f); S.surfaces = S.surfaces.filter((x) => x !== f); S.sel.delete(f.id); renderAll(); }
    Guide.show('tapFloor');
  }
};
async function guidedTap(x, y) {
  let m = null, lv = null;
  try {
    if (!SAM.encoded && SAM.loading && !SAM.failed) { loader('Getting your photo ready', 'Almost there', null); await waitFor(() => SAM.encoded || SAM.failed, 45000); loader(false); }
    if (SAM.encoded) {
      const r = await SAM.decode([[x, y, 1]]), order = levelOrder(r); let best = null;
      const below = y / W.h > 0.55;
      order.forEach((k, li) => {
        const lg = k === r.pick ? r.mask : upLow(r.low, k), st = maskStats(binMask(lg)); if (st.frac < 0.004) return;
        const sc = below ? st.frac + st.bottom * 1.2 + (st.top > 0.1 ? 0.3 : -0.8) : st.frac - st.bottom * 0.6;
        if (!best || sc > best.sc) best = { sc, lg, li };
      });
      if (best) { m = logitsToMask(best.lg, true); lv = order.length > 1 ? { low: r.low, pick: r.pick, mask: r.mask, order, li: best.li } : null; }
    }
  } catch (e) { m = null; }
  loader(false);
  if (!m) m = regionGrow(x, y, null);
  const s = m ? addRegion(m, { lv }) : null;
  if (!s) { Guide.show('drawFloor'); return; }
  Guide.hide();
}

/* ---------------------------------------------------------------- tools */
function setTool(t, fromGuide) {
  if (!fromGuide && Guide.step && t !== 'select') Guide.hide();
  if (t === S.tool && t === 'compare') t = 'select';
  S.tool = t; S.outline = [];
  $('#compare').classList.toggle('on', t === 'compare');
  if (t !== 'select') { hoverTint = null; hoverSurf = null; tip(null); }
  if ((t === 'add' || t === 'erase' || t === 'persp') && !selS()) toast('Select a floor or a wall first.');
  ov.style.cursor = t === 'select' ? 'pointer' : t === 'compare' ? 'ew-resize' : t === 'persp' ? 'default' : 'crosshair';
  renderSelBar(); renderBar(); setHint(); draw();
}
function setHint() {
  const tap = isTouch() ? 'Tap' : 'Click';
  const H = {
    select: S.surfaces.length ? (isTouch() ? 'Tap a floor or wall to choose a product' : 'Hover the photo · Click a floor or wall to choose a product') : `${tap} a surface in your photo`,
    add: 'Paint over areas the product should cover · <kbd>Esc</kbd> when done', erase: 'Paint over furniture or edges to clear them · <kbd>Esc</kbd> when done',
    outline: `${tap} the corners of the area · ${tap} the first point to finish`,
    persp: 'Drag the corners until the grid follows the surface · Drag inside to shift the pattern',
    compare: 'Drag to compare before and after'
  };
  const h = $('#hint'); h.innerHTML = Guide.step ? '' : (H[S.tool] || ''); h.style.display = Guide.step ? 'none' : '';
}
const brushR = () => 36 * (W.w / Math.max(dispW, 1)) * 0.5 / S.zoom;
function evPt(e) { const r = ov.getBoundingClientRect(); const sx = (e.clientX - r.left) / r.width * dispW, sy = (e.clientY - r.top) / r.height * dispH; return { sx, sy, x: sx / dispW * W.w, y: sy / dispH * W.h }; }
function surfaceAt(x, y) {
  const i = Math.floor(clamp(y, 0, W.h - 1)) * W.w + Math.floor(clamp(x, 0, W.w - 1));
  for (let k = S.surfaces.length - 1; k >= 0; k--) if (S.surfaces[k].mask[i] > 127) return S.surfaces[k];
  return null;
}
function tip(e, title, sub) {
  const t = $('#tip');
  if (!e) { t.classList.remove('show'); return; }
  const r = $('#stage').getBoundingClientRect();
  t.innerHTML = esc(title) + (sub ? `<small>${esc(sub)}</small>` : '');
  let x = e.clientX - r.left, y = e.clientY - r.top;
  if (x > r.width - 200) x -= 200; if (y > r.height - 70) y -= 60;
  t.style.left = x + 'px'; t.style.top = y + 'px'; t.classList.add('show');
}
let lastMove = null;
const UI = {
  setHoverMask(h) {
    if (S.tool !== 'select' || hoverSurf || !pointer || surfaceAt(h.x, h.y)) return;
    if (h.count < 50) { hoverTint = null; tip(null); draw(); return; }
    hoverTint = tintFrom(h.mask); if (lastMove) tip(lastMove, 'Add this area', h.n > 1 ? `Click to add · scroll for size ${h.li + 1} of ${h.n}` : 'Click to add'); draw();
  }
};
let drag = null;
function paint(x, y, add) {
  const s = selS(); if (!s) return;
  const r = brushR(), r2 = r * r, m = s.mask;
  const x0 = Math.max(0, Math.floor(x - r)), x1 = Math.min(W.w - 1, Math.ceil(x + r)), y0 = Math.max(0, Math.floor(y - r)), y1 = Math.min(W.h - 1, Math.ceil(y + r));
  for (let yy = y0; yy <= y1; yy++) for (let xx = x0; xx <= x1; xx++) {
    const d2 = (xx - x) ** 2 + (yy - y) ** 2; if (d2 > r2) continue;
    const a = clamp((r - Math.sqrt(d2)) / Math.max(1.5, r * 0.25), 0, 1) * 255, i = yy * W.w + xx;
    if (add) { m[i] = Math.max(m[i], a); if (a > 127) for (const o of S.surfaces) if (o !== s) o.mask[i] = Math.min(o.mask[i], 255 - a); }
    else m[i] = Math.min(m[i], 255 - a);
  }
}
function strokeTo(x, y, add) {
  const last = drag.last; const r = brushR(); const d = Math.hypot(x - last[0], y - last[1]); const n = Math.max(1, Math.ceil(d / (r * 0.3)));
  for (let k = 1; k <= n; k++) paint(lerp(last[0], x, k / n), lerp(last[1], y, k / n), add);
  drag.last = [x, y];
  const s = selS(); s.maskHi = null; GL.maskTex(s); if (add) for (const o of S.surfaces) if (o !== s) { o.maskHi = null; GL.maskTex(o); }
  s.v++; draw();
}
function finishOutline(extend) {
  if (S.outline.length < 3) { if (!Guide.step) S.outline = []; draw(); return; }
  const c = document.createElement('canvas'); c.width = W.w; c.height = W.h; const ctx = c.getContext('2d');
  ctx.fillStyle = '#fff'; ctx.beginPath(); S.outline.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]))); ctx.closePath(); ctx.fill();
  const d = ctx.getImageData(0, 0, W.w, W.h).data, m = new Uint8Array(W.w * W.h);
  for (let i = 0; i < m.length; i++) m[i] = d[i * 4 + 3];
  S.outline = [];
  if (Guide.step === 'drawFloor') {
    const f = addRegion(m);
    if (f) { Guide.hide(); setTool('select'); }
    draw(); return;
  }
  const s = selS();
  if (extend && s) { pushUndo(); exclusive(m, s); for (let i = 0; i < m.length; i++) s.mask[i] = Math.max(s.mask[i], m[i]); refreshSurface(s); renderBar(); draw(); }
  else { addRegion(m); setTool('select'); }
  draw();
}
async function clickSelect(x, y, e, sx, sy) {
  const mk = markerAt(sx, sy);
  if (mk) { toggleSel(mk); return; }
  const hit = surfaceAt(x, y);
  const hoverWas = Hover.last; Hover.clear();
  const s = selS();
  if (S.source === 'photo' && Guide.step === 'tapFloor' && !hit) { await guidedTap(x, y); return; }
  if (hit) {
    if (Guide.step === 'tapFloor') Guide.hide();
    if (S.selKind === hit.kind && ofKind(hit.kind).length > 1) toggleSel(hit);
    else selectAllOf(hit.kind);
    return;
  }
  // Only the scanned floor and walls can be picked. Clicking anything else
  // (furniture, plants, the TV) clears the selection.
  if (S.sel.size) setSelection(S.selKind, []);
  nudgeOnce();
}
let nudged = false;
function nudgeOnce() {
  if (nudged) return; nudged = true;
  toast('Only floors and walls can be changed. If part of one is missing, select it and use ⋮ › Paint more area.', 5200);
}
function setLevel(s, d) {
  const lv = s.lv; if (!lv) return;
  const li = clamp(lv.li + d, 0, lv.order.length - 1); if (li === lv.li) return;
  pushUndo(); lv.li = li;
  const k = lv.order[li], m = logitsToMask(k === lv.pick ? lv.mask : upLow(lv.low, k), true);
  exclusive(m, s); s.mask = m; if (S.source === 'photo') s.H = geomFor(s.kind, m, s.height);
  refreshSurface(s); openPop('area'); draw();
}
function bindStage() {
  ov.addEventListener('pointerdown', (e) => {
    if (!W.w) return; const p = evPt(e); pointer = [p.sx, p.sy];
    ov.setPointerCapture(e.pointerId); closePop(); $('#menu').classList.remove('show');
    if (S.tool === 'compare') { drag = { t: 'split' }; S.split = clamp(p.sx / dispW, 0, 1); draw(); return; }
    if (S.tool === 'add' || S.tool === 'erase') { if (!selS()) { toast('Select a surface first, then paint.'); return; } pushUndo(); drag = { t: 'brush', last: [p.x, p.y] }; paint(p.x, p.y, S.tool === 'add'); strokeTo(p.x, p.y, S.tool === 'add'); return; }
    if (S.tool === 'persp') {
      const s = selS(); if (!s) return; if (!s.hq) s.hq = handleQuad(s); if (!s.hq) return;
      const q = s.hq.quad.map((c) => toScreen(c[0], c[1]));
      const hit = q.findIndex((c) => Math.hypot(c[0] - p.sx, c[1] - p.sy) < (e.pointerType === 'touch' ? 26 : 16) / S.zoom);
      pushUndo();
      if (hit >= 0) drag = { t: 'corner', i: hit };
      else { const G = M3.inv(s.H); const a = M3.ap(G, p.x, p.y); drag = { t: 'shift', start: a, orig: s.orig.slice() }; }
      return;
    }
    if (S.tool === 'outline') {
      if (S.outline.length >= 3) { const f = toScreen(S.outline[0][0], S.outline[0][1]); if (Math.hypot(f[0] - p.sx, f[1] - p.sy) < 14 / S.zoom) { finishOutline(e.shiftKey); return; } }
      S.outline.push([p.x, p.y]); draw(); return;
    }
    if (S.tool === 'select') drag = { t: 'click', x: p.x, y: p.y, sx: p.sx, sy: p.sy, cx: e.clientX, cy: e.clientY, pan0: S.pan.slice(), e: { shiftKey: e.shiftKey, altKey: e.altKey } };
  });
  ov.addEventListener('pointermove', (e) => {
    if (!W.w) return; const p = evPt(e); pointer = [p.sx, p.sy]; lastMove = { clientX: e.clientX, clientY: e.clientY };
    if (drag && drag.t === 'click' && S.zoom > 1 && Math.hypot(e.clientX - drag.cx, e.clientY - drag.cy) > 6) drag.t = 'pan';
    if (drag && drag.t === 'pan') { S.pan = [drag.pan0[0] + e.clientX - drag.cx, drag.pan0[1] + e.clientY - drag.cy]; applyZoom(); return; }
    if (drag && drag.t === 'split') { S.split = clamp(p.sx / dispW, 0, 1); draw(); return; }
    if (drag && drag.t === 'brush') { strokeTo(p.x, p.y, S.tool === 'add'); return; }
    if (drag && drag.t === 'corner') {
      const s = selS(); s.hq.quad[drag.i] = [clamp(p.x, -W.w * 0.2, W.w * 1.2), clamp(p.y, -W.h * 0.2, W.h * 1.2)];
      const r = s.hq.rect; const H = homography([[r[0], r[1]], [r[2], r[1]], [r[2], r[3]], [r[0], r[3]]], s.hq.quad);
      if (H && M3.inv(H)) { s.H = H; s.G = M3.inv(H); s.horizon = s.G[7] ? -(s.G[6] * W.w / 2 + s.G[8]) / s.G[7] : -1e4; }
      draw(); return;
    }
    if (drag && drag.t === 'shift') {
      const s = selS(); const a = M3.ap(s.G, p.x, p.y); if (a[2] <= 0) return;
      const du = (a[0] - drag.start[0]) * 100 / s.scale, dv = (a[1] - drag.start[1]) * 100 / s.scale;
      const c = Math.cos(s.ang * Math.PI / 180), sn = Math.sin(s.ang * Math.PI / 180);
      s.orig = [drag.orig[0] - (c * du + sn * dv), drag.orig[1] - (-sn * du + c * dv)]; draw(); return;
    }
    if (S.tool === 'select' && e.pointerType !== 'touch' && !drag) {
      const mk = markerAt(p.sx, p.sy);
      if (mk) { tip(e, KIND[mk.kind], S.sel.has(mk.id) ? 'Click to deselect' : 'Click to select'); ov.style.cursor = 'pointer'; return; }
      const hit = surfaceAt(p.x, p.y);
      if (hit) {
        const pr = prodOf(hit);
        tip(e, KIND[hit.kind], pr ? pr.name : 'Click to choose a product');
        if (hoverSurf !== hit) { hoverSurf = hit; hoverTint = S.sel.has(hit.id) ? null : prodOf(hit) ? tintCanvas(hit.mask, [255, 255, 255], 46, tintC, true) : tintFrom(hit.mask); draw(); }
      } else {
        if (hoverSurf) { hoverSurf = null; hoverTint = null; draw(); }
        tip(null);
      }
      return;
    }
    if (S.tool !== 'select') draw();
  });
  const up = async () => {
    const d = drag; drag = null;
    if (!d) return;
    if (d.t === 'brush') { const s = selS(); refreshSurface(s); for (const o of S.surfaces) if (o !== s) o.v++; renderBar(); draw(); }
    if (d.t === 'corner' || d.t === 'shift') { const s = selS(); surfaceStats(s); draw(); }
    if (d.t === 'click') await clickSelect(d.x, d.y, d.e, d.sx, d.sy);
  };
  ov.addEventListener('pointerup', up); ov.addEventListener('pointercancel', () => { drag = null; });
  ov.addEventListener('pointerleave', (e) => { if (e.pointerType === 'touch') return; pointer = null; tip(null); if (S.tool === 'select') { hoverTint = null; hoverSurf = null; Hover.clear(); } draw(); });
  ov.addEventListener('dblclick', () => { if (S.tool === 'outline') finishOutline(false); });
  ov.addEventListener('wheel', (e) => {
    if (e.ctrlKey || e.metaKey) { e.preventDefault(); setZoom(S.zoom * (e.deltaY < 0 ? 1.25 : 0.8)); return; }
    if (S.tool === 'select' && !hoverSurf && Hover.last && Hover.step(e.deltaY < 0 ? 1 : -1)) e.preventDefault();
  }, { passive: false });
}

/* ---------------------------------------------------------------- sidebar */
const thumbs = new Map();
function thumbFor(p, px = 168) {
  const k = p.id + ':' + px;
  if (thumbs.has(k)) return thumbs.get(k);
  const c = document.createElement('canvas'); GL.thumb(p, c, px); thumbs.set(k, c); return c;
}
function copyCanvas(src, cls) { const c = document.createElement('canvas'); c.width = src.width; c.height = src.height; c.getContext('2d').drawImage(src, 0, 0); if (cls) c.className = cls; return c; }
function matches(p, ignoreCat) {
  const f = S.f, q = f.q.trim().toLowerCase();
  if (!ignoreCat && S.cat && !p.use.includes(S.cat)) return false;
  if (f.color && p.color !== f.color) return false;
  if (f.finish && p.finish !== f.finish) return false;
  if (f.material && p.material !== f.material) return false;
  if (f.brand && p.brand !== f.brand) return false;
  if (q && !(`${p.name} ${p.brand} ${p.sku || ''} ${p.collection || ''} ${p.material} ${p.finish} ${p.color} ${p.size.join('x')} ${p.use.map((u) => KINDS[u]).join(' ')}`.toLowerCase().includes(q))) return false;
  return true;
}
const HEART = '<svg class="i" viewBox="0 0 24 24"><path d="M12 20s-7-4.4-7-10a4 4 0 0 1 7-2.6A4 4 0 0 1 19 10c0 5.6-7 10-7 10z"/></svg>';
function card(p) {
  const b = document.createElement('div'); b.className = 'card'; b.dataset.id = p.id; b.setAttribute('role', 'button'); b.tabIndex = 0;
  b.setAttribute('aria-label', `${p.brand} ${p.name}, ${p.priceLabel}`);
  const th = document.createElement('div'); th.className = 'th';
  th.append(copyCanvas(thumbFor(p)));
  const on = document.createElement('span'); on.className = 'on-b'; on.textContent = 'Applied';
  const h = document.createElement('button'); h.type = 'button'; h.className = 'heart' + (S.favs.has(p.id) ? ' on' : ''); h.innerHTML = HEART;
  h.setAttribute('aria-label', S.favs.has(p.id) ? 'Remove from favourites' : 'Add to favourites'); h.setAttribute('aria-pressed', S.favs.has(p.id));
  h.addEventListener('click', (e) => { e.stopPropagation(); toggleFav(p.id); });
  th.append(on, h);
  const br = document.createElement('div'); br.className = 'br'; br.textContent = p.brand;
  const nm = document.createElement('div'); nm.className = 'nm'; nm.textContent = p.name;
  const sk = document.createElement('div'); sk.className = 'sku'; sk.textContent = p.sku ? 'SKU ' + p.sku : (p.collection || p.material);
  const pr = document.createElement('div'); pr.className = 'pr' + (p.price == null ? ' req' : ''); pr.textContent = p.priceLabel;
  const mo = document.createElement('button'); mo.type = 'button'; mo.className = 'link more'; mo.textContent = 'More details →';
  mo.addEventListener('click', (e) => { e.stopPropagation(); openDetails(p.id); });
  b.append(th, br, nm, sk, pr, mo);
  b.addEventListener('click', () => applyProduct(p.id));
  b.addEventListener('keydown', (e) => { if (e.key === 'Enter' && e.target === b) applyProduct(p.id); });
  return b;
}
function renderSide() {
  $$('#sTabs button').forEach((b) => b.classList.toggle('on', b.dataset.tab === S.tab));
  $('#favN').textContent = S.favs.size;
  const crumb = $('#crumb'), body = $('#sBody'); body.textContent = ''; crumb.textContent = '';
  const fb = $('#filterBtn'); fb.classList.toggle('on', S.showFilters || !!(S.f.color || S.f.finish || S.f.material || S.f.brand)); fb.setAttribute('aria-expanded', S.showFilters);
  renderFilters();
  if (S.tab === 'favs') {
    crumb.innerHTML = '<b>Favourites</b>';
    const list = allProducts().filter((p) => S.favs.has(p.id) && matches(p, true));
    if (!list.length) { body.innerHTML = `<div class="empty">${S.favs.size ? 'No favourites match your search.' : 'Tap the heart on any product to keep it here.'}</div>`; return; }
    const g = document.createElement('div'); g.className = 'plist'; list.forEach((p) => g.append(card(p))); body.append(g); renderCatalogState(); return;
  }
  if (!S.cat) {
    crumb.innerHTML = '<b>Products</b>';
    if (S.f.q.trim()) {
      const list = allProducts().filter((p) => matches(p, true));
      const g = document.createElement('div'); g.className = 'plist'; list.forEach((p) => g.append(card(p)));
      if (!list.length) g.innerHTML = '<div class="empty">No products match your search.</div>';
      body.append(g); renderCatalogState(); return;
    }
    const intro = document.createElement('p'); intro.className = 's-intro';
    intro.textContent = S.surfaces.length ? 'Click a surface in your photo, or pick a category.' : 'Pick a category to browse.';
    const cats = document.createElement('div'); cats.className = 'cats';
    for (const [k, label] of CATS_ON) {
      const ps = allProducts().filter((p) => p.use.includes(k)), n = ofKind(k).length;
      const b = document.createElement('button'); b.type = 'button'; b.className = 'cat';
      const t = document.createElement('div'); t.innerHTML = `<b>${esc(label)}</b><span>${ps.length} products${n ? ` · ${n} in your photo` : ''}</span>`;
      const ar = document.createElement('span'); ar.innerHTML = '<svg class="i" viewBox="0 0 24 24"><path d="m9 18 6-6-6-6"/></svg>';
      const c = copyCanvas(thumbFor(ps[0] || PRODUCTS[0])); b.append(c, t, ar);
      b.addEventListener('click', () => openCat(k));
      cats.append(b);
    }
    body.append(intro, cats);
    if (S.own.length) { const h = document.createElement('p'); h.className = 's-intro'; h.style.marginTop = '20px'; h.textContent = 'Your product photos'; const g = document.createElement('div'); g.className = 'plist'; S.own.forEach((p) => g.append(card(p))); body.append(h, g); }
    return;
  }
  const back = document.createElement('button'); back.type = 'button'; back.textContent = 'Products'; back.addEventListener('click', () => { S.cat = null; renderSide(); });
  const sep = document.createElement('span'); sep.textContent = '›';
  const cur = document.createElement('b'); cur.textContent = CATS.find((c) => c[0] === S.cat)[1];
  crumb.append(back, sep, cur);
  const list = allProducts().filter((p) => p.own || matches(p));
  const g = document.createElement('div'); g.className = 'plist';
  list.filter((p) => !p.own || matches(p, true)).forEach((p) => g.append(card(p)));
  if (!g.children.length) g.innerHTML = '<div class="empty">No products match these filters.</div>';
  const own = document.createElement('button'); own.type = 'button'; own.className = 'link'; own.style.marginTop = '22px'; own.textContent = '+ Try a product photo';
  own.addEventListener('click', () => openModal('mOwn'));
  body.append(g, own);
  renderCatalogState();
}
function renderFilters() {
  const box = $('#filters'); box.hidden = !S.showFilters; if (!S.showFilters) return;
  const pool = allProducts().filter((p) => S.tab === 'favs' || !S.cat || p.use.includes(S.cat));
  const grp = (key, label, vals, fmtv) => {
    const vs = vals.filter((v) => pool.some((p) => p[key] === v)); if (vs.length < 2) return '';
    return `<div class="fl-row"><div class="fl-lbl">${label}</div><button class="chip${!S.f[key] ? ' on' : ''}" data-f="${key}" data-v="">All</button>${vs.map((v) => `<button class="chip${S.f[key] === v ? ' on' : ''}" data-f="${key}" data-v="${esc(v)}">${fmtv ? fmtv(v) : esc(v)}</button>`).join('')}</div>`;
  };
  box.innerHTML = grp('color', 'Colour', COLORS.map((c) => c[0]), (v) => `<i style="background:${COLORS.find((c) => c[0] === v)[1]}"></i>${esc(v)}`) + grp('finish', 'Finish', FINISHES) + grp('material', 'Material', MATERIALS) + grp('brand', 'Brand', BRANDS);
}
function openCat(k) {
  S.cat = k; S.tab = 'products';
  if (S.selKind !== k && ofKind(k).length) selectAllOf(k); else renderSide();
  if (!ofKind(k).length && S.surfaces.length && S.source === 'photo') toast(`Click the ${KIND[k].toLowerCase()} in your photo to mark it.`);
}
function renderCatalogState() {
  const ids = new Set(selected().map((s) => s.productId));
  $$('#sBody .card[data-id]').forEach((c) => c.classList.toggle('on', ids.has(c.dataset.id)));
}
function toggleFav(id) {
  S.favs.has(id) ? S.favs.delete(id) : S.favs.add(id);
  Store.set('favs', [...S.favs].filter((x) => !x.startsWith('own-')));
  $$(`.card[data-id="${CSS.escape(id)}"] .heart`).forEach((h) => { const on = S.favs.has(id); h.classList.toggle('on', on); h.setAttribute('aria-pressed', on); h.setAttribute('aria-label', on ? 'Remove from favourites' : 'Add to favourites'); });
  $('#favN').textContent = S.favs.size;
  if (S.tab === 'favs') renderSide();
  if ($('#mDetails').classList.contains('show') && detailsId === id) openDetails(id);
}
function applyProduct(id) {
  const p = byIdAny(id); if (!p) return;
  let targets = selected();
  if (!targets.length) {
    const k = S.selKind || S.cat || p.use[0];
    targets = ofKind(k);
    if (!targets.length) {
      S.last[k] = id;
      if (S.source === 'photo') Guide.show('tapFloor'); else toast(`This room has no ${KIND[k].toLowerCase()}. Pick another category.`);
      return;
    }
    setSelection(k, targets.map((s) => s.id));
  }
  pushUndo(); targets.forEach((s, i) => setProduct(s, p, i > 0)); renderCatalogState(); renderBar(); draw();
}

/* ---------------------------------------------------------------- bottom bar */
const IC = {
  layout: '<svg class="i" viewBox="0 0 24 24"><rect x="3" y="3" width="8" height="8"/><rect x="13" y="3" width="8" height="8"/><rect x="3" y="13" width="8" height="8"/><rect x="13" y="13" width="8" height="8"/></svg>',
  rotate: '<svg class="i" viewBox="0 0 24 24"><path d="M20 11a8 8 0 1 0-2.3 5.7"/><path d="M20 4v7h-7"/></svg>',
  grout: '<svg class="i" viewBox="0 0 24 24"><path d="M3 9h18M3 15h18M9 3v18M15 3v18"/></svg>',
  scale: '<svg class="i" viewBox="0 0 24 24"><path d="M15 3h6v6M9 21H3v-6M21 3l-7 7M3 21l7-7"/></svg>',
  light: '<svg class="i" viewBox="0 0 24 24"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>',
  refl: '<svg class="i" viewBox="0 0 24 24"><path d="M3 12h18"/><path d="M7 9l5-6 5 6z"/><path d="M7 15l5 6 5-6z" opacity=".45"/></svg>',
  area: '<svg class="i" viewBox="0 0 24 24"><path d="M4 18 8 5l9 3 3 11z"/><circle cx="4" cy="18" r="1.5"/><circle cx="8" cy="5" r="1.5"/><circle cx="17" cy="8" r="1.5"/><circle cx="20" cy="19" r="1.5"/></svg>',
  remove: '<svg class="i" viewBox="0 0 24 24"><path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3"/></svg>'
};
function renderBar() {
  const sel = selected(), s = sel[0], p = prodOf(s);
  const chip = $('#pchip'); chip.textContent = '';
  const prods = [...new Set(sel.map((x) => x.productId))];
  if (!s) { chip.className = 'pchip none'; chip.textContent = S.surfaces.length ? 'Select a floor or a wall' : 'Mark a surface to start'; chip.disabled = true; }
  else if (!p || prods.length > 1) { chip.className = 'pchip none'; chip.disabled = true; chip.textContent = prods.length > 1 ? `${sel.length} ${KINDS[s.kind]} · mixed products` : `${sel.length > 1 ? sel.length + ' ' + KINDS[s.kind] : KIND[s.kind]} · pick a product on the left`; }
  else {
    chip.className = 'pchip'; chip.disabled = false;
    const t = document.createElement('div'); t.className = 't';
    t.innerHTML = `<small>${esc(p.brand)}${sel.length > 1 ? ` · ${sel.length} ${KINDS[s.kind]}` : ''}</small><b>${esc(p.name)}</b><span>${esc(p.sku ? 'SKU ' + p.sku + ' · ' : '')}${esc(p.priceLabel)}</span><u>Product details</u>`;
    chip.append(copyCanvas(thumbFor(p)), t);
  }
  const C = $('#ctrls'); C.textContent = '';
  const has = !!s, prod = !!p, tiles = prod && !p.cont;
  const items = [
    ['layout', 'Layout', tiles], ['rotate', 'Rotate', prod], ['grout', 'Grout', tiles], ['scale', 'Scale', prod],
    ['light', 'Lighting', prod], ['refl', 'Reflections', prod && s.kind !== 'wall' && p.gloss > 0.2], ['area', 'Area', has], ['remove', 'Remove', has]
  ];
  for (const [k, label, on] of items) {
    const b = document.createElement('button'); b.type = 'button'; b.className = 'ctl' + (k === 'remove' ? ' danger' : '') + (S.pop === k ? ' on' : ''); b.dataset.pop = k; b.disabled = !on;
    b.innerHTML = IC[k] + esc(label); b.addEventListener('click', () => (S.pop === k ? closePop() : openPop(k)));
    C.append(b);
  }
}
function closePop() { S.pop = null; $('#pop').classList.remove('show'); $$('#ctrls .ctl').forEach((b) => b.classList.remove('on')); }
function numRow(k, label, min, max, step, unit, toUi, fromUi) {
  const s = selS(), v = toUi(s[k]);
  return `<div class="row"><label for="r_${k}">${label}</label><div class="num"><input type="number" id="n_${k}" data-k="${k}" min="${min}" max="${max}" step="${step}" value="${+v.toFixed(2)}"><span>${unit}</span></div><input type="range" id="r_${k}" data-k="${k}" min="${min}" max="${max}" step="${step}" value="${v}"></div>`;
}
const CONV = {
  ang: [(v) => v, (v) => v], grout: [(v) => v * 10, (v) => v / 10], depth: [(v) => v * 100, (v) => v / 100], scale: [(v) => v * 100, (v) => v / 100],
  light: [(v) => v * 100, (v) => v / 100], detail: [(v) => v * 100, (v) => v / 100], bright: [(v) => v * 100, (v) => v / 100], refl: [(v) => v * 100, (v) => v / 100]
};
function openPop(k) {
  const sel = selected(), s = sel[0]; if (!s) return; const p = prodOf(s);
  S.pop = k; const pop = $('#pop');
  $$('#ctrls .ctl').forEach((b) => b.classList.toggle('on', b.dataset.pop === k));
  const head = (t) => `<h4>${t}<button type="button" data-close-pop aria-label="Close"><svg class="i" viewBox="0 0 24 24"><path d="M6 6l12 12M18 6 6 18"/></svg></button></h4>`;
  const R = (key, label, min, max, step, unit) => numRow(key, label, min, max, step, unit, CONV[key][0], CONV[key][1]);
  const td = p ? tileDims(p) : [60, 60], rect = Math.max(...td) / Math.min(...td) >= 1.8;
  let h = '';
  if (k === 'layout') h = head('Layout') + `<div class="seg g2">${PATTERNS.map(([v, l]) => `<button type="button" data-pat="${v}" class="${s.pat === v ? 'on' : ''}" ${v === 3 && !rect ? 'disabled title="Herringbone needs rectangular tiles"' : ''}>${l}</button>`).join('')}</div><p class="note">Drag inside the surface with “Adjust perspective” to move where the first tile starts.</p><div class="acts"><button class="btn sm" type="button" data-act="center">Reset start point</button></div>`;
  if (k === 'rotate') h = head('Rotation') + R('ang', 'Angle', -180, 180, 1, '°') + `<div class="acts">${[0, 45, 90, -45].map((a) => `<button class="btn sm" type="button" data-ang="${a}">${a}°</button>`).join('')}</div>`;
  if (k === 'grout') h = head('Grout') + R('grout', 'Joint width', 0, 10, 0.5, 'mm') + R('depth', 'Joint depth', 0, 100, 1, '%') + `<div class="row" style="margin-bottom:6px"><label>Colour</label></div><div class="swatches">${GROUTS.map(([c, n]) => `<button type="button" style="background:${c}" title="${n}" aria-label="${n} grout" data-gc="${c}" class="${s.groutColor.toLowerCase() === c ? 'on' : ''}"></button>`).join('')}<input type="color" id="gcPick" value="${s.groutColor}" aria-label="Custom grout colour" title="Any colour"></div>`;
  if (k === 'scale') h = head('Tile scale') + R('scale', 'Scale', 25, 300, 1, '%') + `<p class="note">${p && p.sizeKnown !== false ? `Shown at ${esc(p.sizeLabel)} when the scale is 100%.` : 'Scale is approximate until the exact size is confirmed.'}</p><div class="acts"><button class="btn sm" type="button" data-scale="1">Reset to 100%</button></div>`;
  if (k === 'light') h = head('Lighting') + R('light', 'Room light on the tiles', 0, 100, 1, '%') + R('detail', 'Shadow detail', 0, 100, 1, '%') + R('bright', 'Brightness', 50, 150, 1, '%');
  if (k === 'refl') h = head('Reflections') + R('refl', 'Strength', 0, 150, 1, '%') + '<p class="note">Polished and glossy finishes mirror the room. Matt finishes stay flat.</p>';
  if (k === 'area') h = head(sel.length > 1 ? `${sel.length} ${KINDS[s.kind]}` : s.name) + `<div class="row" style="margin-bottom:6px"><label>This surface is a</label></div><div class="seg">${Object.entries(KIND).filter(([kk]) => ACTIVE.includes(kk)).map(([kk, l]) => `<button type="button" data-kind="${kk}" class="${s.kind === kk ? 'on' : ''}">${l}</button>`).join('')}</div>`
    + (s.lv && sel.length === 1 ? `<div class="row" style="margin-bottom:6px"><label>Selected area</label><span style="font-size:12px;color:var(--muted)">size ${s.lv.li + 1} of ${s.lv.order.length}</span></div><div class="seg"><button type="button" data-lvl="-1" ${s.lv.li === 0 ? 'disabled' : ''}>Smaller</button><button type="button" data-lvl="1" ${s.lv.li === s.lv.order.length - 1 ? 'disabled' : ''}>Larger</button></div>` : '')
    + `<div class="acts"><button class="btn sm" type="button" data-tool="persp">Perspective</button><button class="btn sm" type="button" data-act="reauto">Auto-fit</button></div>`
    + estimateHtml(sel);
  if (k === 'remove') h = head('Remove') + `<div class="acts" style="display:grid"><button class="btn" type="button" data-act="clear" ${p ? '' : 'disabled'}>Remove product</button><button class="btn" type="button" data-act="del" style="color:var(--danger);border-color:var(--danger)">Delete ${sel.length > 1 ? 'these areas' : 'this area'}</button></div>`;
  pop.innerHTML = h; pop.classList.add('show');
  const btn = $(`#ctrls [data-pop="${k}"]`), bar = $('#bar').getBoundingClientRect();
  if (btn) { const r = btn.getBoundingClientRect(); const w = pop.offsetWidth; pop.style.left = clamp(r.left - bar.left + r.width / 2 - w / 2, 8, bar.width - w - 8) + 'px'; }
  bindPop(pop, k);
}
function estimateHtml(sel) {
  let area = 0, cost = 0, priced = true, any = false;
  for (const s of sel) { if (!Number.isFinite(s.area) || s.area <= 0.1 || s.area > 400) continue; any = true; area += s.area; const p = prodOf(s); if (p && p.price != null) cost += s.area * 1.1 * p.price; else priced = false; }
  if (!any) return '';
  return `<p class="note" style="margin:12px 0 0">About <b>${fmt(area, 1)} m²</b> visible${priced && cost ? ` · ≈ QAR ${Math.round(cost).toLocaleString('en-GB')} incl. 10% cuts` : ''}. Areas behind furniture aren't counted, so measure on site before ordering.</p>`;
}
function bindPop(pop, k) {
  const sel = selected(), s = sel[0];
  const each = (fn) => sel.forEach(fn);
  pop.querySelector('[data-close-pop]').addEventListener('click', closePop);
  $$('[data-pat]', pop).forEach((b) => b.addEventListener('click', () => { pushUndo(); each((x) => { x.pat = +b.dataset.pat; }); openPop(k); draw(); }));
  $$('[data-ang]', pop).forEach((b) => b.addEventListener('click', () => { pushUndo(); each((x) => { x.ang = +b.dataset.ang; }); openPop(k); draw(); }));
  $$('[data-scale]', pop).forEach((b) => b.addEventListener('click', () => { pushUndo(); each((x) => { x.scale = 1; }); openPop(k); draw(); }));
  $$('[data-gc]', pop).forEach((b) => b.addEventListener('click', () => { pushUndo(); each((x) => { x.groutColor = b.dataset.gc; }); openPop(k); draw(); }));
  const pick = $('#gcPick', pop); if (pick) { let pushed = false; pick.addEventListener('input', () => { if (!pushed) { pushUndo(); pushed = true; } each((x) => { x.groutColor = pick.value; }); $$('[data-gc]', pop).forEach((b) => b.classList.remove('on')); draw(); }); }
  $$('input[data-k]', pop).forEach((inp) => {
    let pushed = false; const key = inp.dataset.k, [, from] = CONV[key];
    const set = (raw) => {
      if (!pushed) { pushUndo(); pushed = true; }
      let v = clamp(+raw, +inp.min, +inp.max); if (!Number.isFinite(v)) return;
      if (key === 'ang' && inp.type === 'range') for (const sn of [-180, -90, -45, 0, 45, 90, 180]) if (Math.abs(v - sn) < 3) v = sn;
      each((x) => { x[key] = from(v); });
      $$(`input[data-k="${key}"]`, pop).forEach((o) => { if (o !== inp) o.value = o.type === 'number' ? +v.toFixed(2) : v; });
      if (key === 'detail') { clearTimeout(inp._t); inp._t = setTimeout(() => { each((x) => computeShade(x)); draw(); }, 60); }
      draw();
    };
    inp.addEventListener('input', () => set(inp.value));
    inp.addEventListener('change', () => { pushed = false; });
  });
  $$('[data-kind]', pop).forEach((b) => b.addEventListener('click', () => {
    const kind = b.dataset.kind; if (s.kind === kind && sel.every((x) => x.kind === kind)) return; pushUndo();
    each((x) => { x.kind = kind; if (S.source === 'photo' || !x.H0) { x.H0 = x.H0 || x.H; x.H = geomFor(kind, x.mask, x.height); } refreshSurface(x); });
    setSelection(kind, sel.map((x) => x.id)); openPop('area');
  }));
  $$('[data-lvl]', pop).forEach((b) => b.addEventListener('click', () => setLevel(s, +b.dataset.lvl)));
  $$('[data-tool]', pop).forEach((b) => b.addEventListener('click', () => { closePop(); if (sel.length > 1) setSelection(s.kind, [s.id]); setTool(b.dataset.tool); }));
  $$('[data-act]', pop).forEach((b) => b.addEventListener('click', () => {
    const a = b.dataset.act;
    if (a === 'center') { pushUndo(); each((x) => { x.orig = [0, 0]; }); draw(); }
    if (a === 'clear') { pushUndo(); each((x) => { x.productId = null; }); closePop(); renderBar(); renderCatalogState(); draw(); }
    if (a === 'del') { closePop(); pushUndo(); for (const x of sel) { GL.freeSurface(x); } S.surfaces = S.surfaces.filter((x) => !S.sel.has(x.id)); S.sel = new Set(); if (!ofKind(S.selKind).length) S.selKind = null; renderAll(); }
    if (a === 'reauto') {
      pushUndo();
      if (S.source === 'photo') { W.cam = estimateCamera(detectSegments(W.gray, W.w, W.h), W.w, W.h); const f = floorS(); if (f) W.cam = fitPitchToFloor(W.cam, f.mask); }
      each((x) => { if (S.source === 'sample' && x.H0) x.H = x.H0; else if (S.source === 'photo') x.H = geomFor(x.kind, x.mask, x.height); x.orig = [0, 0]; x.scale = 1; x.ang = 0; refreshSurface(x, true); });
      draw(); toast('Back to the automatic fit.');
    }
  }));
}

/* ---------------------------------------------------------------- details modal */
let detailsId = null;
function openDetails(id) {
  const p = byIdAny(id); if (!p) return; detailsId = id;
  const on = selected().filter((s) => s.productId === id), fav = S.favs.has(id);
  const body = $('#detBody'); body.textContent = '';
  const left = document.createElement('div'); left.append(copyCanvas(thumbFor(p, 420)));
  const right = document.createElement('div');
  const rows = [['SKU', p.sku], ['Collection', p.collection], ['Size', p.sizeKnown === false ? 'See product page' : p.sizeLabel], ['Finish', p.finish], ['Material', p.material], ['Country', p.country], ['Suitable for', p.use.map((u) => KINDS[u]).join(', ').replace(/^./, (c) => c.toUpperCase())]].filter((r) => r[1]);
  right.innerHTML = `<div class="br">${esc(p.brand)}</div><h2 id="dName">${esc(p.name)}</h2><span class="dots"></span>
    <div class="price${p.price == null ? ' req' : ''}">${esc(p.priceLabel)}</div>
    <dl>${rows.map(([a, b]) => `<dt>${a}</dt><dd>${esc(b)}</dd>`).join('')}</dl>
    <div class="acts"><button class="btn solid" type="button" id="dApply">${on.length ? 'Applied' : selected().length ? 'Apply to selected' : 'Try in my room'}</button>
    <button class="btn" type="button" id="dFav">${HEART.replace('class="i"', 'class="i" style="' + (fav ? 'fill:currentColor;color:var(--accent)' : '') + '"')}${fav ? 'Saved' : 'Favourite'}</button>
    ${p.url ? `<a class="btn" href="${esc(p.url)}" target="_blank" rel="noopener">Go to product page</a>` : ''}</div>
    ${on.length ? estimateHtml(on) : ''}
    <p class="fine">${p.own ? 'Your own product photo.' : 'Preview texture is a close match made for this visualizer. Colour and veining vary by batch, so please see the real tile in the showroom.'}</p>`;
  body.append(left, right);
  $('#dApply').addEventListener('click', () => { applyProduct(id); closeModals(); });
  $('#dFav').addEventListener('click', () => toggleFav(id));
  openModal('mDetails');
}

/* ---------------------------------------------------------------- save / share */
function renderImage() {
  const gl = GL.gl, w = photoCanvas.width, h = photoCanvas.height;
  const fb = GL.fbo(w, h); gl.viewport(0, 0, w, h); scene(0);
  const buf = new Uint8Array(w * h * 4); gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, buf);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.deleteFramebuffer(fb.f); gl.deleteTexture(fb.t);
  const c = document.createElement('canvas'); c.width = w; c.height = h; const ctx = c.getContext('2d');
  const im = ctx.createImageData(w, h);
  for (let y = 0; y < h; y++) im.data.set(buf.subarray((h - 1 - y) * w * 4, (h - y) * w * 4), y * w * 4);
  ctx.putImageData(im, 0, 0);
  ctx.font = `500 ${Math.round(w / 60)}px Jost,Arial,sans-serif`; ctx.fillStyle = 'rgba(255,255,255,.9)'; ctx.shadowColor = 'rgba(0,0,0,.45)'; ctx.shadowBlur = 6;
  ctx.fillText('CASAMIA  ·  ROOM VISUALIZER', w * 0.02, h - w * 0.02);
  drawNow(); return c;
}
function saveImage() {
  if (!GL.photo) return;
  renderImage().toBlob((b) => {
    const url = URL.createObjectURL(b); $('#saveImg').src = url; openModal('mSave');
    try { const a = document.createElement('a'); a.href = url; a.download = 'casamia-room.jpg'; document.body.append(a); a.click(); a.remove(); } catch (e) { /* sandboxed */ }
  }, 'image/jpeg', 0.92);
}
function summaryText() {
  const lines = ['My room design – Casamia Room Visualizer', ''];
  let total = 0, priced = true, n = 0;
  for (const s of S.surfaces) {
    const p = prodOf(s); if (!p) continue; n++;
    lines.push(`• ${s.name}: ${p.brand} ${p.name}${p.sku ? ' (SKU ' + p.sku + ')' : ''} – ${p.priceLabel}`);
    lines.push(`   ${p.material}, ${p.finish}${p.sizeKnown === false ? '' : ', ' + p.sizeLabel}`);
    if (!p.cont) lines.push(`   Layout: ${PATTERNS.find((x) => x[0] === s.pat)[1]}${s.ang ? `, rotated ${Math.round(s.ang)}°` : ''} · Grout ${fmt(s.grout * 10, 1)} mm, ${GROUTS.find((g) => g[0] === s.groutColor.toLowerCase())?.[1] || s.groutColor}`);
    if (Number.isFinite(s.area) && s.area > 0.2 && s.area < 400) { lines.push(`   About ${fmt(s.area, 1)} m² visible`); if (p.price != null) total += s.area * 1.1 * p.price; else priced = false; }
  }
  if (!n) lines.push('Nothing chosen yet.');
  else if (total) lines.push('', `Rough material cost: ≈ QAR ${Math.round(total).toLocaleString('en-GB')}${priced ? '' : ' for the priced items'} incl. 10% for cuts.`);
  lines.push('', 'Quantities are estimated from a photo. Please measure on site before ordering.');
  return lines.join('\n');
}
function openShare() { $('#sumText').value = summaryText(); openModal('mShare'); }

/* ---------------------------------------------------------------- modals */
function openModal(id) { $('#' + id).classList.add('show'); }
function closeModals() { $$('.modal').forEach((m) => m.classList.remove('show')); }
function bindModals() {
  $$('.modal').forEach((m) => m.addEventListener('click', (e) => { if (e.target === m || e.target.closest('[data-close]')) m.classList.remove('show'); }));
  $('#copySum').addEventListener('click', async () => {
    try { await navigator.clipboard.writeText($('#sumText').value); toast('Copied. Paste it into WhatsApp or an email.'); }
    catch (e) { $('#sumText').select(); toast('Select the text and copy it.'); }
  });
  $('#shareImg').addEventListener('click', () => { closeModals(); saveImage(); });
  $('#ownFile').addEventListener('change', async (e) => {
    const f = e.target.files[0]; if (!f) return;
    try { S.ownImg = await createImageBitmap(f, { imageOrientation: 'from-image' }); }
    catch (err) { const u = URL.createObjectURL(f); S.ownImg = await loadImg(u); }
    $('#ownFileName').textContent = f.name; $('#ownAdd').disabled = false;
  });
  $('#ownFinish').addEventListener('click', (e) => { const b = e.target.closest('button'); if (!b) return; S.ownFinish = b.dataset.v; $$('#ownFinish button').forEach((x) => x.classList.toggle('on', x === b)); });
  $('#ownAdd').addEventListener('click', () => {
    const w = clamp(+$('#ownW').value || 60, 5, 400), h = clamp(+$('#ownH').value || 60, 5, 400);
    const p = { id: 'own-' + Date.now(), own: true, brand: 'Your photo', name: ($('#ownName').value || 'My tile').slice(0, 40), look: 'own', material: 'Your tile', finish: S.ownFinish, size: [w, h], sizeLabel: `${w}×${h} cm`, color: '', use: ['floor', 'wall', 'counter'], image: S.ownImg, gloss: { Matt: 0.05, Satin: 0.3, Polished: 0.85 }[S.ownFinish], slab: Math.max(w, h), groutColor: '#c9c5bd', priceLabel: 'Your product', price: null };
    S.own.unshift(p); closeModals(); renderSide(); applyProduct(p.id);
    S.ownImg = null; $('#ownAdd').disabled = true; $('#ownFileName').textContent = 'Choose image';
  });
}

/* ---------------------------------------------------------------- landing */
function bindLanding() {
  $('#demoRooms').innerHTML = SAMPLES.map((s) => `<button class="room" type="button" data-room="${s.id}"><img src="rooms/${s.id}-thumb.jpg" alt=""><span>${esc(s.name)}</span></button>`).join('');
  $('#demoRooms').addEventListener('click', (e) => { const b = e.target.closest('[data-room]'); if (b) loadSample(b.dataset.room); });
  for (const id of ['fCam', 'fUp']) $('#' + id).addEventListener('change', (e) => { const f = e.target.files[0]; e.target.value = ''; loadPhotoFile(f); });
  const drop = $('#drop');
  ['dragenter', 'dragover'].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add('over'); }));
  ['dragleave', 'drop'].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove('over'); }));
  drop.addEventListener('drop', (e) => loadPhotoFile(e.dataTransfer.files[0]));
  document.addEventListener('dragover', (e) => e.preventDefault());
  document.addEventListener('drop', (e) => { e.preventDefault(); if (e.dataTransfer.files[0]) loadPhotoFile(e.dataTransfer.files[0]); });
  if (isTouch()) { $('#camBtn').hidden = false; $('#drop h2').textContent = 'Upload a photo of your room'; }
  // phone side of the QR flow
  const qs = new URLSearchParams(location.search), hm = /[#&]m=([A-Za-z0-9]{4,8})/.exec(location.hash), code = qs.get('m') || (hm && hm[1]);
  if (code || (isTouch() && matchMedia('(max-width: 860px)').matches)) {
    Relay.init().then((mode) => {
      if (!mode) return;
      $('#phoneSend').hidden = false; if (code) $('#pCode').value = code.toUpperCase();
      if (code) $('#qrBox').hidden = true;
    });
  }
  const send = async (f) => {
    const c = $('#pCode').value.trim().toUpperCase(), st = $('#pStatus');
    if (!f) return;
    if (c.length < 4) { st.textContent = 'Enter the code from your computer first.'; $('#pCode').focus(); return; }
    st.textContent = 'Sending your photo…';
    try { await Relay.send(c, await compressPhoto(f)); st.textContent = 'Sent. Your photo is opening on your computer.'; }
    catch (e) { st.textContent = 'That did not go through. Check the code and try again.'; }
  };
  for (const id of ['pCam', 'pFile']) $('#' + id).addEventListener('change', (e) => { const f = e.target.files[0]; e.target.value = ''; send(f); });
}

/* ---------------------------------------------------------------- init */
function bindUi() {
  $('#back').addEventListener('click', showLanding); $('#change').addEventListener('click', showLanding);
  $('#enhBtn').addEventListener('click', () => toggleOriginal());
  $('#compare').addEventListener('click', () => setTool(S.tool === 'compare' ? 'select' : 'compare'));
  $('#zoomIn').addEventListener('click', () => setZoom(S.zoom + 0.5)); $('#zoomOut').addEventListener('click', () => setZoom(S.zoom - 0.5));
  $('#share').addEventListener('click', openShare); $('#download').addEventListener('click', saveImage);
  $('#pchip').addEventListener('click', () => { const p = prodOf(selS()); if (p) openDetails(p.id); });
  $('#selAll').addEventListener('click', () => selectAllOf(S.selKind));
  $('#selNone').addEventListener('click', () => { S.sel = new Set(); renderCatalogState(); closePop(); renderBar(); renderSelBar(); draw(); });
  $('#menuBtn').addEventListener('click', (e) => { e.stopPropagation(); updUndo(); $('#menu').classList.toggle('show'); });
  document.addEventListener('click', (e) => { if (!e.target.closest('#menu, #menuBtn')) $('#menu').classList.remove('show'); if (S.pop && !e.target.closest('#bar') && !e.target.closest('#ov')) closePop(); });
  $('#menu').addEventListener('click', (e) => {
    const b = e.target.closest('[data-m]'); if (!b) return; const m = b.dataset.m; $('#menu').classList.remove('show');
    if (m === 'undo') undo(); if (m === 'redo') redo();
    if (['add', 'erase', 'persp'].includes(m)) { const s = selS(); if (s && S.sel.size > 1) setSelection(s.kind, [s.id]); setTool(m); }
    if (m === 'outline') setTool('outline');
    if (m === 'rescan') { if (S.source === 'photo') { for (const s of S.surfaces) GL.freeSurface(s); S.surfaces = []; S.sel = new Set(); S.selKind = null; renderAll(); analyse(); } else loadSample(S.sampleId); }
    if (m === 'own') openModal('mOwn'); if (m === 'quote') openShare();
  });
  $('#sTabs').addEventListener('click', (e) => { const b = e.target.closest('[data-tab]'); if (!b) return; S.tab = b.dataset.tab; renderSide(); });
  $('#q').addEventListener('input', (e) => { S.f.q = e.target.value; renderSide(); });
  $('#filterBtn').addEventListener('click', () => { S.showFilters = !S.showFilters; renderSide(); });
  $('#filters').addEventListener('click', (e) => { const b = e.target.closest('[data-f]'); if (!b) return; S.f[b.dataset.f] = b.dataset.v; renderSide(); });
  document.addEventListener('keydown', (e) => {
    if (e.target.matches('input, textarea, select')) return;
    if ($('#app').hidden) return;
    const k = e.key.toLowerCase();
    if ((e.ctrlKey || e.metaKey) && k === 'z') { e.preventDefault(); e.shiftKey ? redo() : undo(); return; }
    if ((e.ctrlKey || e.metaKey) && k === 'y') { e.preventDefault(); redo(); return; }
    if (e.key === 'Escape') { if ($('.modal.show')) closeModals(); else if (S.pop) closePop(); else if (S.outline.length) { S.outline = []; draw(); } else setTool('select'); return; }
    if (e.key === 'Enter' && S.tool === 'outline') { finishOutline(e.shiftKey); return; }
    if (e.key === '+' || e.key === '=') { setZoom(S.zoom + 0.5); return; }
    if (e.key === '-') { setZoom(S.zoom - 0.5); return; }
    if ((e.key === ']' || e.key === '[') && S.tool === 'select') { if (Hover.last && !hoverSurf) Hover.step(e.key === ']' ? 1 : -1); else if (selS()) setLevel(selS(), e.key === ']' ? 1 : -1); return; }
    const map = { v: 'select', b: 'add', e: 'erase', o: 'outline', p: 'persp', c: 'compare' };
    if (map[k] && !e.ctrlKey && !e.metaKey) setTool(map[k]);
  });
  new ResizeObserver(() => layout()).observe($('#stage'));
}
window.addEventListener('unhandledrejection', (e) => { console.warn('[visualizer]', e.reason); loader(false); scan(false); if (S.source === 'photo' && !S.surfaces.length && !Guide.step && !$('#app').hidden) Guide.show('tapFloor'); });
window.addEventListener('error', (e) => { console.warn('[visualizer]', e.message); loader(false); });
function start() {
  bindLanding();
  if (!GL.init(glCanvas)) {
    $('#drop').innerHTML = '<h2>Open in a newer browser</h2><small>Use the latest Chrome, Safari or Edge to try products on a photo of your room.</small>';
    return;
  }
  bindUi(); bindStage(); bindModals(); setTool('select'); updUndo(); renderSide(); renderBar();
  showLanding();
}
start();
})();
