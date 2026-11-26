# Nabina Ceramic Room Visualizer

A standalone web page. Customers photograph a room, and the page finds the floor and walls, works out the perspective, and lays Nabina tiles on them to scale.

## Run it

The page has to be opened from a web server. Double-clicking `index.html` won't work, because browsers block the AI model from loading off `file://`.

Pick one of these, run it inside this folder, then open http://localhost:8080:

    python3 -m http.server 8080
    npx serve -l 8080 .

To put it online, upload the whole folder as-is to any static host: the client's server, Netlify, Vercel, S3 or cPanel.

## Files

| File | What it is |
|---|---|
| index.html | Page layout and styles |
| app.js | Everything else: catalogue, perspective, tile rendering, tools |
| sam-worker.js | Runs the room-detection model in the background |
| ort.wasm.min.js, ort-wasm-simd.wasm | ONNX Runtime Web 1.17.3 (MIT licence) |
| models/sam-encoder.onnx, sam-decoder.onnx | MobileSAM image encoder + SAM mask decoder (Apache-2.0), about 45 MB. The decoder is modified to return all 4 selection sizes. |
| rooms/ | The 3 sample rooms (photo, surface map, perspective data) |

The models download the first time someone uploads a photo, about 55 MB including the runtime. Serve the `.onnx` and `.wasm` files with long cache headers so returning visitors skip the download. Also make sure the server sends `.wasm` as `application/wasm`.

## Merging into nabinaceramic.com

1. **Simplest:** host this folder at, for example, `nabinaceramic.com/visualizer/` and link to it from the menu or from product pages.
   - Use an iframe if it must sit inside an existing page: `<iframe src="/visualizer/" style="width:100%;height:100vh;border:0" allow="camera"></iframe>`.
2. **Real products:** in `app.js`, replace the `PRODUCTS` list (search for `const PRODUCTS`) with their catalogue feed. Each product needs:
   - `id`, `name`, `size: [w, h]` in cm, `finish`, `material`, `color`, `use: ['floor','wall']`
   - `image`: a loaded `Image` of the tile face, the same way "Use a tile photo" works. Set `own: true`-style handling, or reuse that code path.
   - `url`: the product page link
3. **Open a product directly:** a product page can link to `/visualizer/#tile=<id>`, which you would add as a small handler.
4. **Quote flow:** the "Get a quote" button builds a text summary. Point it at their WhatsApp or quote form.

## Notes

- Works in current Chrome, Safari, Edge and Firefox (needs WebGL 2).
- Quantities are estimates from a photo and assume the phone was held about 1.45 m high. The tile scale slider corrects this.
