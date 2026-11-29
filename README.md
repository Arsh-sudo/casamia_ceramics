# Casamia Room Visualizer

A standalone web page for casamiauae.com. A customer uploads a photo of a room (or sends it from their phone by scanning a QR code). The page scans the photo for floors and walls and lays any tile or slab on them in true perspective.

The product list currently uses Nabina Ceramic's range as a stand-in until Casamia's own feed is connected.

## Departments

The MVP shows Tiles only (floor tiles and wall tiles). Sanitary ware, Furniture & lighting and Kitchens & worktops are set up in `DEPARTMENTS` in app.js. To switch one on, set `on: true` and give its products `dept: '<id>'`.

## Photo enhancement

Every uploaded photo is corrected before the scan:
- colour balance
- exposure
- shadow lift
- noise reduction
- sharpening

It's measured per photo, capped, and never adds or removes anything. The "Enhanced" button in the top bar switches to the original photo and back. Demo rooms are not enhanced.

## Only floors and walls are selectable

After the scan, only the detected floor and walls react to hover and click. Furniture, plants, TVs and anything else in the photo can't be selected or tiled; they stay in front of the new surface. Edge fixes (Paint more area, Erase area, Draw a new area) are in the ⋮ menu.

Countertop detection is built but switched off: set `ENABLE_COUNTERS = true` in app.js (search for it) to turn it back on.

## What customers get

- **Start screen:** drag and drop a photo, upload from mobile (QR code plus a 6-letter code), their recent rooms (kept in their own browser), and three demo rooms.
- **Loading and scan:** a circular loader, then a scan sweep while the page finds the floor, the walls and any countertops. Each found surface then lights up with its label.
- **Hover labels:** hovering a surface says "Floor", "Wall" or "Countertop".
- **Wall selection:** clicking a wall selects every wall and puts a marker on each. The bar at the top has "Select all" and "Deselect all", and clicking a marker or a wall toggles just that one. Countertops work the same way.
- **Product bar (left):**
  - categories: Floors, Walls, Countertops; picking a surface opens its category automatically
  - search and filters for colour, finish, material and brand
  - a heart on every product, with a Favourites tab (kept in their browser)
  - "More details" on each product
- **Settings bar (bottom):** the applied product (click it for full details), plus:
  - Layout: straight, brick, ⅓ offset, herringbone
  - Rotate: −180° to 180°, typed or slider
  - Grout: width 0–10 mm, depth, any colour
  - Scale: 25–300%
  - Lighting: room light, shadow detail, brightness
  - Reflections, for polished floors and worktops
  - Area: change the surface type, grow or shrink it, paint, erase, perspective
  - Remove
- **Top bar:** Back, Compare (before and after), Zoom, Share (the selection list with a rough cost), Download, Change room, and a ⋮ menu with undo/redo and the editing tools.

## Run it

    node server.js            # http://localhost:8080   (PORT=3000 node server.js to change)

`server.js` has no dependencies. It serves the files and runs the small relay that carries a phone photo to the computer.

Any static host also works (Vercel, Netlify, cPanel, `python3 -m http.server`). There, "Upload from mobile" automatically uses the free public relay at ntfy.sh instead: the phone uploads the photo to a random topic made from the 6-letter code, and the computer listens on that topic. Files there expire after 3 hours and are limited to 15 MB. Anyone who guesses the code could see the photo, so for production run `server.js` (or port its three endpoints to a Vercel function with storage) to keep photos on Casamia's own server.

The page must be opened over http(s), not by double-clicking the file.

### Phone upload relay

| Call | What it does |
|---|---|
| `GET /api/relay/ping` | Returns `casamia-relay` (how the page knows the relay exists) |
| `POST /api/relay/CODE` | Body is the image (JPEG/PNG, up to 12 MB). Kept 10 minutes. |
| `GET /api/relay/CODE` | Returns the image once and then deletes it, or 204 if nothing has arrived yet. The computer polls this every 1.5 s. |

The QR code links to the same page with `?m=CODE`, so the phone opens straight to "Send a photo to your computer". The site needs HTTPS in production: phones only offer the camera on secure pages.

If Casamia's site is PHP or similar, the same three endpoints are about 30 lines to port.

## Files

| File | What it is |
|---|---|
| index.html | Layout and styles, in Casamia's look: white, Jost, uppercase labels, square buttons, terracotta accent |
| app.js | Catalogue, detection logic, perspective, rendering, UI, relay client (built from src/ in the dev copy) |
| server.js | Static server and phone relay |
| sam-worker.js | Runs the segmentation model off the main thread |
| ort.wasm.min.js, ort-wasm-simd.wasm | ONNX Runtime Web 1.17.3 (MIT licence) |
| models/*.onnx | MobileSAM encoder + SAM decoder (Apache-2.0), about 45 MB |
| lib/qrcode.js | qrcode-generator (MIT licence) |
| rooms/ | Demo rooms: living room, kitchen (with countertop and island) and bathroom |

## Plugging in the real catalogue

In `app.js`, search for `const PRODUCTS`. Each product has:

- `id`, `brand`, `name`, and optionally `collection`
- `sku`, and `price` (per m², or `null` to show "Price on request")
- `country`, `material`, `finish`, `color`
- `size: [w, h]` in cm; set `sizeKnown: false` to hide an unconfirmed size
- `use`: any of `'floor'`, `'wall'`, `'counter'`
- `url`: the product page link
- `image`: an `Image` of the tile face, which replaces the procedural preview texture

Five products carry the real SKU and QAR price shown in Nabina's own visualizer: MAR280, BRUAE543, ROCF1Q0B54011, BCWL710 and POR007. The rest are representative items from brands and ranges Nabina lists, with no invented SKUs or prices. All preview textures are close stand-ins until product images are connected.

## How detection works

- **Floor:** a grid of probes with the segmentation model, then the pieces are joined by colour. Upright objects are rejected.
- **Walls:** large regions that cross the horizon line. A ceiling sits entirely above the horizon, and furniture sits mostly below it. A wall that turns a corner is split, and each part gets its own perspective.
- **Countertops:** wide, flat bands below the horizon that have something other than floor directly beneath them, which keeps rugs and low tables out. Worktop height is measured from where the cabinet meets the floor, with 90 cm as the default.
- **When unsure:** nothing ever shows an error. If no floor is found, a card asks the customer to click it, and every surface type can be changed in Area.

## Notes

- Needs WebGL 2 (current Chrome, Safari, Edge, Firefox).
- Quantities and costs are estimates from a photo, plus 10% for cuts. Customers are told to measure on site.
- The first scan downloads about 55 MB. Serve `.onnx` and `.wasm` with long cache headers.
