// Run with:  node tests/parity.mjs      Proves that the browser network equals the Python network.
import { readFileSync } from 'node:fs';
import assert from 'node:assert/strict';
import { Network, normalise, toText, bestWords } from '../website/recogniser.js';

const load = name => JSON.parse(readFileSync(new URL(`../website/assets/${name}`, import.meta.url)));
const net = new Network(load('model_unseen.json')), lexicon = load('lexicon.json'), { vector, probs } = load('parity.json');

net.probabilities(vector).forEach((p, i) => assert.ok(Math.abs(p - probs[i]) < 1e-4));

const points = Array.from({ length: 21 }, (_, i) => ({ x: 0.3 + 0.02 * i, y: 0.8 - 0.03 * (i % 7) }));
const mirrored = points.map(p => ({ x: 1 - p.x, y: p.y }));
const a = normalise(points, 640, 480, false), b = normalise(mirrored, 640, 480, true);
a.forEach((v, i) => assert.ok(Math.abs(v - b[i]) < 1e-9));

for (const word of lexicon) {
  const rows = word.letters.map(id => net.labels.map(l => (l.id === id ? 0.9 : 0.002)));
  assert.equal(bestWords(rows, lexicon, net.index, 1)[0].word, word.word);
}
assert.equal(toText(['GA', 'O', 'RA', 'KHA', 'AA'], net.labels), 'गोरखा');
console.log('parity ok:', lexicon.length, 'words');
