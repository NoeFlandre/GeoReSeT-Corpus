// The hero image of the dataset card: the whole pipeline in hand-drawn icons (rough.js).
//
// OpenStreetMap polygons link to websites, `description` tags and Wikipedia /
// Wikivoyage articles; their text is split into sentences in 85 languages, two LLMs
// label each sentence for land-use relevance, NLLB translates it to English and
// Harrier embeds it, and the corpus lands on the Hub, each sentence tied to its polygon.
// `heroSvg()` returns a self-contained SVG (the font is embedded); run this file to
// render it to PNG, the format the Hugging Face card shows:
//
//   npm ci && npm run build
//
// The style is shared with the GeoReSeT-Corpus-Assessment and GeoReSeT-geotagged-photos
// cards, so the three read as a set.
import { readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";

import rough from "roughjs/bundled/rough.esm.js";

export const WIDTH = 1460;
export const HEIGHT = 420;
const PALETTE = 64;

// Field notebook: warm earth tones on paper, soft hatching, a handwritten hand.
const STYLE = {
  background: "#fbf6ec",
  ink: "#3b2f2a",
  muted: "#7a6a5c",
  paper: "#fffdf8",
  fills: {
    text: "#4f7cac",
    photo: "#d0663a",
    predict: "#8e5f9e",
    truth: "#6f9a55",
    score: "#e0a526",
  },
  hatching: {
    fillStyle: "hachure",
    hachureGap: 6,
    fillWeight: 1.6,
    hachureAngle: -41,
  },
  roughness: 1.5,
  strokeWidth: 2.2,
  font: "Patrick Hand",
};

// One shape or label of the drawing, kept as data so the labels can be listed.
// A shape's ``fill`` is a role of STYLE.fills (hatched), "paper", "ink" or none;
// ``solid`` fills a small shape flat, where hatching would be noise.
const box = (x, y, w, h, fill, options = {}) => ({
  kind: "box",
  x,
  y,
  w,
  h,
  fill,
  ...options,
});
const ellipse = (x, y, w, h, fill, options = {}) => ({
  kind: "ellipse",
  x,
  y,
  w,
  h,
  fill,
  ...options,
});
const polygon = (points, fill) => ({ kind: "polygon", points, fill });
const line = (points, strokeWidth = STYLE.strokeWidth) => ({
  kind: "line",
  points,
  strokeWidth,
});
const arrow = (points) => ({ kind: "arrow", points });
const dot = (x, y, size = 14) => ({ kind: "dot", x, y, size });
const text = (x, y, value, size, options = {}) => ({
  kind: "text",
  x,
  y,
  value,
  size,
  ...options,
});
const title = (x, y, value) => text(x, y, value, 28, { bold: true });
const caption = (x, y, value) => text(x, y, value, 19, { muted: true });

// --- Icons: (x, y) is the top-left corner of each ----------------------------

// An OpenStreetMap way: a closed polygon with its nodes.
const POLYGON = [
  [10, 40],
  [70, 0],
  [130, 30],
  [118, 110],
  [50, 130],
  [0, 95],
];
const polygonIcon = (x, y) => [
  polygon(
    POLYGON.map(([dx, dy]) => [x + dx, y + dy]),
    "truth",
  ),
  ...POLYGON.map(([dx, dy]) => dot(x + dx, y + dy, 12)),
];

const websiteIcon = (x, y) => [
  box(x, y, 100, 76, "text"),
  box(x + 10, y + 22, 80, 44, "paper"),
  ...[14, 28, 42].map((dx) =>
    ellipse(x + dx, y + 11, 8, 8, "paper", { solid: true }),
  ),
];

const tagIcon = (x, y) => [
  polygon(
    [
      [x, y + 38],
      [x + 30, y + 4],
      [x + 100, y + 4],
      [x + 100, y + 72],
      [x + 30, y + 72],
    ],
    "text",
  ),
  ellipse(x + 28, y + 38, 16, 16, "paper", { solid: true }),
  ...[0, 1].map((k) =>
    line(
      [
        [x + 48, y + 28 + k * 20],
        [x + 88, y + 28 + k * 20],
      ],
      2,
    ),
  ),
];

const bookIcon = (x, y) => [
  polygon(
    [
      [x, y + 8],
      [x + 50, y + 18],
      [x + 50, y + 80],
      [x, y + 70],
    ],
    "text",
  ),
  polygon(
    [
      [x + 50, y + 18],
      [x + 100, y + 8],
      [x + 100, y + 70],
      [x + 50, y + 80],
    ],
    "text",
  ),
];

const sentencesIcon = (x, y) => [
  box(x, y, 96, 120, "text"),
  box(x + 14, y + 16, 68, 88, "paper"),
  ...[0, 1, 2, 3].map((k) =>
    line(
      [
        [x + 24, y + 34 + k * 17],
        [x + 72 - (k === 3) * 20, y + 34 + k * 17],
      ],
      2,
    ),
  ),
];

const bubbleIcon = (x, y) => [
  polygon(
    [
      [x + 40, y + 88],
      [x + 28, y + 122],
      [x + 72, y + 92],
    ],
    "predict",
  ),
  ellipse(x + 75, y + 55, 150, 100, "predict"),
  ...[-30, 0, 30].map((dx) => dot(x + 75 + dx, y + 55)),
];

const vectorIcon = (x, y) => [
  box(x + 20, y, 110, 100, "paper"),
  ...[30, 75, 50, 90, 20, 60].map((w, k) =>
    box(x + 30, y + 10 + k * 14, w, 10, "predict", { solid: true }),
  ),
];

const hubIcon = (x, y) => [
  box(x, y + 20, 150, 110, "score"),
  ellipse(x + 75, y + 130, 150, 40, "score"),
  ellipse(x + 75, y + 20, 150, 40, "paper"),
  line(
    [
      [x, y + 65],
      [x + 150, y + 65],
    ],
    1.6,
  ),
];

const SCENE = [
  // The places, and the three kinds of text linked to them.
  ...polygonIcon(25, 140),
  title(90, 320, "OSM polygons"),
  caption(90, 348, "386 regions"),
  line([
    [170, 210],
    [205, 210],
  ]),
  dot(205, 210),
  arrow([
    [205, 210],
    [225, 100],
    [255, 75],
  ]),
  arrow([
    [205, 210],
    [255, 210],
  ]),
  arrow([
    [205, 210],
    [225, 320],
    [255, 345],
  ]),
  ...websiteIcon(270, 35),
  title(450, 68, "websites"),
  caption(450, 96, "fetched pages"),
  ...tagIcon(270, 172),
  title(450, 206, "descriptions"),
  caption(450, 234, "OSM tags"),
  ...bookIcon(270, 302),
  title(450, 346, "Wikipedia"),
  caption(450, 374, "and Wikivoyage"),
  // Every text is split into sentences, in its language.
  arrow([
    [540, 75],
    [600, 120],
    [640, 175],
  ]),
  arrow([
    [550, 215],
    [640, 215],
  ]),
  arrow([
    [540, 355],
    [600, 310],
    [640, 255],
  ]),
  ...sentencesIcon(660, 150),
  title(708, 310, "sentences"),
  caption(708, 338, "85 languages"),
  // Two LLMs label each sentence; NLLB translates it and Harrier embeds it.
  arrow([
    [775, 210],
    [835, 210],
  ]),
  ...bubbleIcon(850, 150),
  title(925, 310, "LFM2.5 · Gemma"),
  caption(925, 338, "land use? yes · no"),
  arrow([
    [1010, 210],
    [1070, 210],
  ]),
  ...vectorIcon(1065, 160),
  title(1130, 310, "NLLB · Harrier"),
  caption(1130, 338, "English · embeddings"),
  arrow([
    [1210, 210],
    [1260, 210],
  ]),
  ...hubIcon(1275, 140),
  title(1350, 330, "on the Hub"),
  caption(1350, 358, "tied to its polygon"),
];

/** Every label of the drawing, in drawing order. */
export const LABELS = SCENE.filter((item) => item.kind === "text").map(
  (item) => item.value,
);

/** Return the drawing as an SVG document; ``seed`` fixes the hand-drawn strokes. */
export function heroSvg(seed = 7) {
  const generator = rough.generator({
    options: {
      seed,
      stroke: STYLE.ink,
      roughness: STYLE.roughness,
      strokeWidth: STYLE.strokeWidth,
    },
  });
  const body = SCENE.map((item) => draw(generator, item)).join("\n");
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${WIDTH} ${HEIGHT}" width="${WIDTH}" height="${HEIGHT}">
<style>${fontFace()}text{font-family:"${STYLE.font}",cursive;text-anchor:middle}</style>
<rect width="${WIDTH}" height="${HEIGHT}" fill="${STYLE.background}"/>
${body}
</svg>
`;
}

function fillOptions(fill, solid = false) {
  if (!fill) return {};
  const flat = { paper: STYLE.paper, ink: STYLE.ink }[fill];
  if (flat) return { fill: flat, fillStyle: "solid" };
  const colour = STYLE.fills[fill];
  return solid
    ? { fill: colour, fillStyle: "solid" }
    : { fill: colour, ...STYLE.hatching };
}

function draw(generator, item) {
  const options = fillOptions(item.fill, item.solid);
  switch (item.kind) {
    case "box":
      return paths(
        generator,
        generator.rectangle(item.x, item.y, item.w, item.h, options),
      );
    case "ellipse":
      return paths(
        generator,
        generator.ellipse(item.x, item.y, item.w, item.h, {
          ...options,
          ...(item.dashed ? { strokeLineDash: [8, 8] } : {}),
        }),
      );
    case "polygon":
      return paths(generator, generator.polygon(item.points, options));
    case "line":
      return paths(
        generator,
        generator.linearPath(item.points, { strokeWidth: item.strokeWidth }),
      );
    case "dot":
      return paths(
        generator,
        generator.circle(item.x, item.y, item.size, {
          ...fillOptions("ink"),
          roughness: 0.6,
        }),
      );
    case "arrow":
      return arrowPaths(generator, item.points);
    default:
      return label(item);
  }
}

// Coordinates to a tenth of a pixel: hatching can differ in the last float digit
// from run to run, and the file is smaller.
const rounded = (d) =>
  d.replace(/-?\d+\.\d+/g, (number) => Number(number).toFixed(1));

function paths(generator, drawable) {
  return generator
    .toPaths(drawable)
    .map(
      (path) =>
        `<path d="${rounded(path.d)}" stroke="${path.stroke}" stroke-width="${path.strokeWidth}" fill="${path.fill ?? "none"}"/>`,
    )
    .join("");
}

// A shaft through ``points`` (curved through three) and a two-stroke head.
function arrowPaths(generator, points) {
  const options = { strokeWidth: STYLE.strokeWidth - 0.5 };
  const [tipX, tipY] = points.at(-1);
  const [fromX, fromY] = points.at(-2);
  const angle = Math.atan2(tipY - fromY, tipX - fromX);
  const barb = (turn) => [
    tipX - 18 * Math.cos(angle + turn),
    tipY - 18 * Math.sin(angle + turn),
  ];
  return [
    points.length > 2
      ? generator.curve(points, options)
      : generator.linearPath(points, options),
    generator.linearPath([barb(0.45), [tipX, tipY], barb(-0.45)], options),
  ]
    .map((drawable) => paths(generator, drawable))
    .join("");
}

function label({ x, y, value, size, bold = false, muted = false }) {
  const weight = bold ? ' font-weight="700"' : "";
  const colour = muted ? STYLE.muted : STYLE.ink;
  const safe = value.replaceAll("&", "&amp;").replaceAll("<", "&lt;");
  return `<text x="${x}" y="${y}" font-size="${size}" fill="${colour}"${weight}>${safe}</text>`;
}

// Patrick Hand (SIL Open Font License), embedded so the SVG renders the same
// anywhere. Its "1" does not read as "l", which matters for F1.
function fontFace() {
  const file = createRequire(import.meta.url).resolve(
    "@fontsource/patrick-hand/files/patrick-hand-latin-400-normal.woff2",
  );
  const data = readFileSync(file).toString("base64");
  return `@font-face{font-family:"${STYLE.font}";src:url(data:font/woff2;base64,${data}) format("woff2")}`;
}

/** Render the drawing to ``output``: a PNG at twice the size, for sharp screens,
 * cut to 64 colours, which keeps the look at a fraction of the bytes. */
async function render(output) {
  const { chromium } = await import("playwright");
  const { default: UPNG } = await import("upng-js");
  const browser = await chromium.launch();
  const page = await browser.newPage({
    viewport: { width: WIDTH, height: HEIGHT },
    deviceScaleFactor: 2,
  });
  await page.setContent(`<body style="margin:0">${heroSvg()}</body>`);
  await page.evaluate(() => document.fonts.ready);
  const image = UPNG.decode(await page.locator("svg").screenshot());
  await browser.close();
  const rgba = UPNG.toRGBA8(image);
  writeFileSync(
    output,
    Buffer.from(UPNG.encode(rgba, image.width, image.height, PALETTE)),
  );
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  await render(process.argv[2] ?? "pipeline.png");
}
