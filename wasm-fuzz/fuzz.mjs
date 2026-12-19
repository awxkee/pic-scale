// Differential fuzzing of the wasm simd128 kernels against the scalar code.
//
//   node fuzz.mjs scalar.wasm simd.wasm      (run.sh builds both)
//
// CASES and SEED come from the environment. PreferQuality has to match the scalar
// build exactly; PreferSpeed may be off by SPEED_TOLERANCE where alpha is not
// premultiplied (its Q0.15 kernels round every tap).
import fs from 'node:fs';

const SPEED_TOLERANCE = 2;
const CASES = Number(process.env.CASES ?? 4000);
const SEED = Number(process.env.SEED ?? 1);
const [scalarPath, simdPath] = process.argv.slice(2);
if (!scalarPath || !simdPath) {
  console.error('usage: node fuzz.mjs scalar.wasm simd.wasm');
  process.exit(2);
}

if (fs.readFileSync(scalarPath).equals(fs.readFileSync(simdPath))) {
  console.error('both builds are the same binary, nothing would be compared');
  process.exit(2);
}

const load = async (path) => {
  const exports = (await WebAssembly.instantiate(fs.readFileSync(path))).instance.exports;
  const size = 1 << 21;
  return { exports, size, src: exports.alloc(size), dst: exports.alloc(size) };
};
const scalar = await load(scalarPath);
const simd = await load(simdPath);

let state = SEED >>> 0;
const rnd = (n) => {
  state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
  return (state >>> 8) % n;
};

const resize = (module, c, quality) => {
  const { exports, src, dst } = module;
  new Uint8Array(exports.memory.buffer, src, c.pixels.length).set(c.pixels);
  // Stale bytes must not pass for output.
  new Uint8Array(exports.memory.buffer, dst, c.dw * c.dh * c.cn).fill(0xa5);
  const failed = exports.resize(src, c.sw, c.sh, dst, c.dw, c.dh, c.cn, c.premul, c.filter, quality);
  if (failed) throw new Error('resize failed');
  return new Uint8Array(exports.memory.buffer, dst, c.dw * c.dh * c.cn).slice();
};

const maxDiff = (a, b) => {
  let max = 0;
  for (let i = 0; i < a.length; i++) max = Math.max(max, Math.abs(a[i] - b[i]));
  return max;
};

const randomCase = () => {
  const cn = [1, 3, 4][rnd(3)];
  const big = rnd(6) === 0;
  const dim = (small, large) => 1 + rnd(big ? large : small);
  const c = {
    cn,
    premul: cn === 4 && rnd(3) === 0 ? 1 : 0,
    filter: rnd(6),
    sw: dim(70, 500), sh: dim(40, 300), dw: dim(70, 400), dh: dim(40, 200),
  };
  // One pass only, so that an error of one axis is not smoothed by the other.
  const axis = rnd(4);
  if (axis === 0) c.dh = c.sh;
  if (axis === 1) c.dw = c.sw;
  c.pixels = new Uint8Array(c.sw * c.sh * cn);
  const mode = rnd(5);
  for (let i = 0; i < c.pixels.length; i++) {
    c.pixels[i] = mode === 0 ? rnd(256)
      : mode === 1 ? rnd(2) * 255
      : mode === 2 ? [0, 1, 127, 128, 254, 255][rnd(6)]
      : mode === 3 ? (i * 7) & 255
      : 255;
  }
  if (cn === 4 && rnd(3) === 0) {
    // Constant alpha takes the path that skips premultiplication.
    const alpha = rnd(2) ? 255 : rnd(256);
    for (let i = 3; i < c.pixels.length; i += 4) c.pixels[i] = alpha;
  }
  return c;
};

const describe = (c) => `${c.sw}x${c.sh} -> ${c.dw}x${c.dh} cn=${c.cn} premul=${c.premul} filter=${c.filter}`;

let failures = 0;
const histogram = {};
for (let i = 0; i < CASES; i++) {
  const c = randomCase();
  const reference = resize(scalar, c, 1);
  const quality = maxDiff(reference, resize(simd, c, 1));
  if (quality !== 0) {
    failures++;
    if (failures <= 10) console.error(`PreferQuality differs by ${quality}: ${describe(c)} (case ${i})`);
  }
  if (!c.premul) {
    const speed = maxDiff(resize(scalar, c, 0), resize(simd, c, 0));
    histogram[speed] = (histogram[speed] ?? 0) + 1;
    if (speed > SPEED_TOLERANCE) {
      failures++;
      if (failures <= 10) console.error(`PreferSpeed differs by ${speed}: ${describe(c)} (case ${i})`);
    }
  }
}

console.log(`seed=${SEED} cases=${CASES} failures=${failures} PreferSpeed max-diff histogram:`, histogram);
process.exit(failures ? 1 : 0);
