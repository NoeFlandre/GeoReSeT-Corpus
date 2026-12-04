// Tests for the hero diagram: run with `npm test`.
import assert from "node:assert/strict";
import { test } from "node:test";

import { HEIGHT, LABELS, WIDTH, heroSvg } from "./hero.mjs";

test("the drawing is the same on every run", () => {
  assert.equal(heroSvg(), heroSvg());
});

test("another seed gives other strokes", () => {
  assert.notEqual(heroSvg(1), heroSvg(2));
});

test("the canvas has the stated size", () => {
  assert.match(heroSvg(), new RegExp(`viewBox="0 0 ${WIDTH} ${HEIGHT}"`));
});

test("every label is written", () => {
  const svg = heroSvg();
  for (const label of LABELS) {
    assert.ok(svg.includes(`>${label.replaceAll("&", "&amp;")}<`), label);
  }
});

test("the pipeline names its places, sources, steps, models and output", () => {
  for (const label of [
    "OSM polygons",
    "websites",
    "descriptions",
    "Wikipedia",
    "sentences",
    "LFM2.5 · Gemma",
    "NLLB · Harrier",
    "on the Hub",
  ]) {
    assert.ok(LABELS.includes(label), label);
  }
});

test("the font travels inside the file", () => {
  assert.match(
    heroSvg(),
    /@font-face\{font-family:"Patrick Hand";[^}]*base64,/,
  );
});
