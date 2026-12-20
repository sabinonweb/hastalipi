// The recognition pipeline in the browser: landmarks -> 42 numbers -> network -> letters -> word.
// It repeats hastalipi/features.py, model.py and spelling.py; tests/parity.mjs checks they agree.

const WRIST = 0, MIDDLE_KNUCKLE = 9;
const GAP_COST = 4.0, FLOOR = 1e-4;
const VOWEL_SIGNS = { A: '', AA: 'ा', I: 'ि', II: 'ी', U: 'ु', UU: 'ू', RE: 'ृ', E: 'े', AI: 'ै', O: 'ो', AU: 'ौ', AM: 'ं', AH: 'ः' };

export const BONES = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17]];

/** points: 21 of {x, y} in 0..1. Width and height undo the stretching of a non-square picture. */
export function normalise(points, width, height, leftHand) {
  const ox = points[WRIST].x * width, oy = points[WRIST].y * height;
  const size = Math.hypot(points[MIDDLE_KNUCKLE].x * width - ox, points[MIDDLE_KNUCKLE].y * height - oy);
  if (!(size > 1e-9)) throw new Error('The wrist and the middle knuckle are at the same point.');
  const out = [];
  for (const p of points) out.push((leftHand ? -1 : 1) * (p.x * width - ox) / size, (p.y * height - oy) / size);
  return out;
}

export class Network {
  constructor(data) {
    this.data = data;
    this.labels = data.labels;
    this.index = Object.fromEntries(data.labels.map((l, i) => [l.id, i]));
  }

  probabilities(vector) {
    let x = vector.map((v, i) => (v - this.data.mean[i]) / this.data.std[i]);
    this.data.layers.forEach((layer, n) => {
      x = layer.w.map((row, r) => row.reduce((sum, w, c) => sum + w * x[c], layer.b[r]));
      if (n < this.data.layers.length - 1) x = x.map(v => Math.max(0, v));
    });
    const max = Math.max(...x), e = x.map(v => Math.exp(v - max)), sum = e.reduce((a, b) => a + b);
    return e.map(v => v / sum);
  }

  top(probs, k = 3) {
    return probs.map((p, i) => ({ p, ...this.labels[i] })).sort((a, b) => b.p - a.p).slice(0, k);
  }
}

/** Write signed letters as Devanagari: a vowel after a consonant becomes a vowel sign. */
export function toText(ids, labels) {
  const text = Object.fromEntries(labels.map(l => [l.id, l.text]));
  let out = '', afterConsonant = false;
  for (const id of ids) {
    if (id in VOWEL_SIGNS) {
      const joins = afterConsonant || (out && (id === 'AM' || id === 'AH'));
      out += joins ? VOWEL_SIGNS[id] : text[id];
      afterConsonant = false;
    } else {
      out += text[id];
      afterConsonant = true;
    }
  }
  return out;
}

function wordCost(rows, letters, index) {
  let row = Array.from({ length: letters.length + 1 }, (_, i) => i * GAP_COST);
  for (const probs of rows) {
    const next = [row[0] + GAP_COST];
    letters.forEach((id, c) => {
      const replace = row[c] - Math.log(Math.max(probs[index[id]], FLOOR));
      next.push(Math.min(replace, row[c + 1] + GAP_COST, next[c] + GAP_COST));
    });
    row = next;
  }
  return row[row.length - 1];
}

/** Rank dictionary words for a list of probability rows, one row per held letter. */
export function bestWords(rows, lexicon, index, k = 3) {
  return lexicon.map(w => ({ ...w, cost: wordCost(rows, w.letters, index) }))
    .sort((a, b) => a.cost - b.cost).slice(0, k);
}

/** MediaPipe's hand detector. Everything is served from vendor/, so no internet is needed. */
export async function createDetector(mode, base = new URL('vendor/', import.meta.url)) {
  const { HandLandmarker } = await import(new URL('vision_bundle.mjs', base));
  const files = {
    wasmLoaderPath: new URL('wasm/vision_wasm_internal.js', base).href,
    wasmBinaryPath: new URL('wasm/vision_wasm_internal.wasm', base).href,
  };
  return HandLandmarker.createFromOptions(files, {
    baseOptions: { modelAssetPath: new URL('hand_landmarker.task', base).href, delegate: 'CPU' },
    runningMode: mode, numHands: 1,
  });
}

/** The first hand in a detector result as {points, vector, left}, or null. */
export function readHand(result, width, height, flip = 'auto') {
  const points = result.landmarks?.[0];
  if (points?.length !== 21) return null;
  const label = result.handedness?.[0]?.[0]?.categoryName;
  const left = flip === 'auto' ? label === LEFT_HAND_LABEL : flip === 'left';
  return { points, label, left, vector: normalise(points, width, height, left) };
}

// What MediaPipe calls a left hand in a picture that is not mirrored (measured, see results/video_test.json).
export const LEFT_HAND_LABEL = 'Left';
