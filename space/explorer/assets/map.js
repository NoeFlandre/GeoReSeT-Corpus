// The world map: a MapLibre dark basemap with deck.gl H3 hexagons on top. Runs as the `js_on_load` of a
// gr.HTML component (`element`, `props`, `trigger` and `watch` come from Gradio; `props.cells` holds the
// density layer, [[cell, n], ...]).
//
// Layers: the density of relevant sentences per cell (log scale, additive blending: dense places glow), the
// cells of the current search's matches with a glowing dot on each (so they show at world zoom), and the
// selected cell. Clicking a cell triggers `pick` with it.
// `props.value` is a JSON string: {matches: [[cell, n, best], ...], selected: cell, focus: cell}.
const { MapboxOverlay, H3HexagonLayer, ScatterplotLayer } = deck;
const RAMP = [[42, 10, 74], [106, 27, 154], [194, 24, 91], [255, 90, 54], [255, 176, 0], [255, 243, 176]];
const MATCH = [255, 61, 139];
const GLOW = { blend: true, blendColorOperation: "add", blendColorSrcFactor: "src-alpha", blendColorDstFactor: "one" };

const map = new maplibregl.Map({
  container: element.querySelector(".gx-map"),
  style: "https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
  center: [10, 28], zoom: 1.4, minZoom: 1, maxZoom: 9,
  attributionControl: { compact: true }, renderWorldCopies: false,
});
map.addControl(new maplibregl.NavigationControl({ showCompass: false }), "bottom-right");
const overlay = new MapboxOverlay({ interleaved: true, layers: [] });
map.addControl(overlay);

let cells = [];
let top = 1;
let labels;

function colour(n) {
  const t = Math.min(1, Math.log1p(n) / Math.log1p(top));
  const x = t * (RAMP.length - 1);
  const i = Math.min(RAMP.length - 2, Math.floor(x));
  const f = x - i;
  const rgb = RAMP[i].map((a, j) => Math.round(a + (RAMP[i + 1][j] - a) * f));
  return [...rgb, Math.round(110 + 145 * t)];
}

function state() {
  try { return JSON.parse(props.value || "{}"); } catch { return {}; }
}

function tooltip({ object, layer }) {
  if (!object) return null;
  const text = layer.id !== "density"
    ? `${object[1].toLocaleString()} match${object[1] === 1 ? "" : "es"} · best ${object[2].toFixed(2)}`
    : `${object[1].toLocaleString()} relevant sentence${object[1] === 1 ? "" : "s"}`;
  return { text, className: "gx-tooltip" };
}

function render() {
  const { matches = [], selected } = state();
  const most = matches.reduce((m, d) => Math.max(m, d[1]), 1);
  const searching = matches.length > 0;
  overlay.setProps({
    getTooltip: tooltip,
    onClick: ({ object }) => object && trigger("pick", { cell: object[0] }),
    layers: [
      new H3HexagonLayer({
        id: "density", data: cells, beforeId: labels, getHexagon: (d) => d[0], getFillColor: (d) => colour(d[1]),
        stroked: false, extruded: false, pickable: !searching, opacity: searching ? 0.25 : 0.9, parameters: GLOW,
        updateTriggers: { getFillColor: top },
      }),
      new H3HexagonLayer({
        id: "matches", data: matches, beforeId: labels, getHexagon: (d) => d[0],
        getFillColor: (d) => [...MATCH, Math.round(110 + 145 * Math.sqrt(d[1] / most))],
        getLineColor: [255, 190, 225, 220], lineWidthMinPixels: 1, stroked: true, extruded: false, pickable: true,
        parameters: GLOW,
      }),
      new ScatterplotLayer({
        id: "glow", data: matches, getPosition: (d) => h3.cellToLatLng(d[0]).reverse(),
        getRadius: (d) => 3 + 7 * Math.sqrt(d[1] / most), radiusUnits: "pixels", getFillColor: [...MATCH, 150],
        stroked: true, getLineColor: [255, 210, 235, 230], lineWidthMinPixels: 1, pickable: true, parameters: GLOW,
      }),
      new H3HexagonLayer({
        id: "selected", data: selected ? [[selected]] : [], getHexagon: (d) => d[0], filled: false, stroked: true,
        extruded: false, getLineColor: [255, 255, 255, 255], lineWidthMinPixels: 2.5,
      }),
    ],
  });
}

function focus() {
  const { focus: cell } = state();
  if (!cell) return;
  const [lat, lng] = h3.cellToLatLng(cell);
  map.flyTo({ center: [lng, lat], zoom: Math.max(map.getZoom(), 5), speed: 1.4 });
}

map.on("load", () => {
  labels = map.getStyle().layers.find((l) => l.type === "symbol")?.id;
  cells = props.cells || [];
  const sorted = cells.map((d) => d[1]).sort((a, b) => a - b);
  top = sorted[Math.floor(sorted.length * 0.99)] || 1;
  render();
  focus();
});
watch("value", () => { render(); focus(); });
