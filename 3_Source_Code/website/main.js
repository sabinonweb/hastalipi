// The page itself: camera, photos, sample words and drawing. The recognition is in recogniser.js.
import { BONES, Network, bestWords, createDetector, readHand, toText } from './recogniser.js';

const HOLD_MS = 800;          // a letter must stay the best guess this long before it is added
const MIN_PROBABILITY = 0.45; // weaker guesses are shown but never added
const HAND_GONE_MS = 400;     // lowering the hand this long allows the same letter again
const COLOURS = ['#E3122D', '#FFB800', '#00A99D'];

const $ = id => document.getElementById(id);
const view = $('view'), ctx = view.getContext('2d');
const json = async name => {
  const res = await fetch(`assets/${name}`);
  if (!res.ok) throw new Error(`Could not load ${name} (HTTP ${res.status}).`);
  return res.json();
};

let net, unseenNet, lexicon, samples, metrics, detectorPromise, detectorMode;
let mode = 'sample', stream = null, frameId = 0, job = 0;   // job changes whenever the source changes
let read = [];                                              // letters so far: {id, text, probs}

/* ---------- messages ---------- */
function say(text, error = false) {
  $('status').textContent = text;
  $('status').classList.toggle('error', error);
}
function explain(err) {
  console.error(err);
  // A file that cannot be fetched from our own server means that the server is no longer running.
  if (/dynamically imported module|Importing a module|Failed to fetch|NetworkError|Load failed/i.test(err.message)) {
    say('The website’s server has stopped. Run “python serve.py” again, then reload this page.', true);
    return;
  }
  say({
    NotAllowedError: 'The camera is blocked. Allow it in the browser’s address bar, then press Start camera.',
    NotFoundError: 'No camera was found. Try Photo or Sample word.',
    NotReadableError: 'Another app is using the camera. Close it and try again.',
  }[err.name] ?? err.message, true);
}

/* ---------- detector ---------- */
async function detector(wanted) {
  detectorPromise ??= createDetector(detectorMode = wanted).catch(err => { detectorPromise = null; throw err; });
  const d = await detectorPromise;
  if (detectorMode !== wanted) { await d.setOptions({ runningMode: wanted }); detectorMode = wanted; }
  return d;
}

/* ---------- drawing ---------- */
function drawBones(c, points, place, width) {
  c.lineCap = 'round';
  for (const [pen, w] of [['#16121F', width * 2.4], ['#FFB800', width]]) {
    c.strokeStyle = pen; c.lineWidth = w; c.beginPath();
    for (const [a, b] of BONES) { c.moveTo(...place(points[a])); c.lineTo(...place(points[b])); }
    c.stroke();
  }
  c.fillStyle = '#FF2E93'; c.strokeStyle = '#16121F'; c.lineWidth = width * .6;
  for (const p of points) { c.beginPath(); c.arc(...place(p), width * 1.25, 0, 7); c.fill(); c.stroke(); }
}

function drawFrame(source, w, h, hand, guess, mirrored) {
  if (view.width !== w || view.height !== h) { view.width = w; view.height = h; }
  ctx.save();
  if (mirrored) { ctx.translate(w, 0); ctx.scale(-1, 1); }
  ctx.drawImage(source, 0, 0, w, h);
  ctx.restore();
  if (!hand) return;
  const place = p => [(mirrored ? 1 - p.x : p.x) * w, p.y * h];
  const unit = Math.max(w, h) / 160, at = hand.points.map(place);
  drawBones(ctx, hand.points, place, unit);
  // the bounding box and label that an OCR program draws around a character
  const xs = at.map(p => p[0]), ys = at.map(p => p[1]), pad = unit * 6;
  const x = Math.min(...xs) - pad, y = Math.min(...ys) - pad, bw = Math.max(...xs) + pad - x, bh = Math.max(...ys) + pad - y;
  ctx.strokeStyle = '#5FE3D6'; ctx.lineWidth = unit * 1.2; ctx.setLineDash([unit * 5, unit * 3]);
  ctx.strokeRect(x, y, bw, bh); ctx.setLineDash([]);
  const label = `${guess.text} ${Math.round(guess.p * 100)}%`;
  ctx.font = `${unit * 9}px Yatra`;
  const tw = ctx.measureText(label).width + unit * 5, tx = Math.max(0, Math.min(x, w - tw)), ty = Math.max(0, y - unit * 13);
  ctx.fillStyle = '#16121F'; ctx.fillRect(tx, ty, tw, unit * 13);
  ctx.fillStyle = '#FFB800'; ctx.fillText(label, tx + unit * 2.5, ty + unit * 9.5);
}

function fit(canvas, source, w, h) {
  const c = canvas.getContext('2d'), s = Math.max(canvas.width / w, canvas.height / h);
  c.clearRect(0, 0, canvas.width, canvas.height);
  const box = [(canvas.width - w * s) / 2, (canvas.height - h * s) / 2, w * s, h * s];
  c.drawImage(source, ...box);
  return { c, box };
}

function drawVector(canvas, vector, width = 4) {
  const c = canvas.getContext('2d'), W = canvas.width, H = canvas.height;
  c.clearRect(0, 0, W, H);
  const pts = Array.from({ length: 21 }, (_, i) => ({ x: vector[2 * i], y: vector[2 * i + 1] }));
  const xs = pts.map(p => p.x), ys = pts.map(p => p.y);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const s = Math.min(W * .78 / (x1 - x0), H * .78 / (y1 - y0), H * .48);
  drawBones(c, pts, p => [W / 2 + (p.x - (x0 + x1) / 2) * s, H / 2 + (p.y - (y0 + y1) / 2) * s], width);
}

function drawSteps(source, w, h, hand, probs) {
  fit($('s1'), source, w, h);
  const { c, box } = fit($('s2'), source, w, h);
  drawBones(c, hand.points, p => [box[0] + p.x * box[2], box[1] + p.y * box[3]], 4);
  drawVector($('s3'), hand.vector);
  const bars = $('s4').getContext('2d'), W = 260, H = 200, best = probs.indexOf(Math.max(...probs));
  bars.clearRect(0, 0, W, H);
  probs.forEach((p, i) => {
    bars.fillStyle = i === best ? '#E3122D' : '#1B2A8A';
    const height = Math.max(2, p * (H - 24));
    bars.fillRect(8 + i * 5, H - 8 - height, 4, height);
  });
}

/* ---------- reading ---------- */
function showGuess(probs, network) {
  const top = probs ? network.top(probs) : [];
  $('letter').textContent = top[0]?.text ?? '?';
  $('top').replaceChildren(...top.map((t, i) => {
    const li = document.createElement('li');
    li.innerHTML = `<b lang="ne"></b><i style="--p:${t.p * 100}%;--c:${COLOURS[i]}"></i><span>${Math.round(t.p * 100)}%</span>`;
    li.firstChild.textContent = t.text;
    return li;
  }));
  return top[0];
}
const ring = part => { $('ring').style.strokeDasharray = `${part * 100} 100`; };

function showText() {
  const flags = $('flags');
  while (flags.children.length > read.length) flags.lastChild.remove();
  for (let i = flags.children.length; i < read.length; i++) {
    const flag = document.createElement('div');
    flag.className = 'flag';
    flag.textContent = read[i].text;
    flags.append(flag);
    flag.scrollIntoView({ block: 'nearest', inline: 'end' });
  }
  const raw = toText(read.map(r => r.id), net.labels);
  const words = read.length > 1 ? bestWords(read.map(r => r.probs), lexicon, net.index) : [];
  $('raw').textContent = raw;
  $('fixed').textContent = words[0]?.word ?? '';
  $('alternatives').textContent = words.length ? `Next closest: ${words[1].word}, ${words[2].word}. The list has ${lexicon.length} names and places.` : '';
  $('s5').innerHTML = words.length ? '<s></s><span></span>' : '';
  if (words.length) { $('s5').firstChild.textContent = raw; $('s5').lastChild.textContent = words[0].word; }
  for (const id of ['undo', 'clear', 'copy']) $(id).disabled = !read.length;
}
function add(probs, network) {
  const best = network.top(probs, 1)[0];
  read.push({ id: best.id, text: best.text, probs });
  showText();
}

/* ---------- camera ---------- */
async function startCamera() {
  const mine = ++job;
  $('camera-button').disabled = true;
  say('Loading the hand detector…');
  try {
    if (!navigator.mediaDevices) throw new Error('This browser only allows the camera on localhost or HTTPS. Start the site with serve.py.');
    const s = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user', width: { ideal: 960 }, height: { ideal: 720 } } });
    if (mine !== job) { s.getTracks().forEach(t => t.stop()); return; }
    stream = s;
    $('video').srcObject = s;
    await $('video').play();
    const d = await detector('VIDEO');
    if (mine !== job) return;
    $('empty').hidden = true;
    $('scan').hidden = false;
    $('camera-button').textContent = 'Stop camera';
    say('Show one hand.');
    watch(d, mine);
  } catch (err) {
    if (mine === job) { stop(); explain(err); }
  } finally {
    $('camera-button').disabled = false;
  }
}

function watch(d, mine) {
  const video = $('video');
  let lastTime = -1, current = null, since = 0, sum = null, count = 0, added = false, seen = 0;
  const step = () => {
    if (mine !== job) return;
    frameId = requestAnimationFrame(step);
    if (video.readyState < 2 || video.currentTime === lastTime) return;
    lastTime = video.currentTime;
    const now = performance.now(), w = video.videoWidth, h = video.videoHeight;
    try {
      const hand = readHand(d.detectForVideo(video, now), w, h, $('flip').value);
      if (!hand) {
        drawFrame(video, w, h, null, null, true);
        showGuess(null); ring(0);
        if (now - seen > HAND_GONE_MS) { current = null; say('Show one hand.'); }
        return;
      }
      seen = now;
      const probs = net.probabilities(hand.vector), best = showGuess(probs, net);
      drawFrame(video, w, h, hand, best, true);
      if (best.p < MIN_PROBABILITY) { current = null; ring(0); say('Not sure yet. Turn your palm to the camera and hold still.'); return; }
      if (best.id !== current) { current = best.id; since = now; sum = probs.map(() => 0); count = 0; added = false; }
      if (added) return;
      sum = sum.map((v, i) => v + probs[i]); count++;
      ring(Math.min(1, (now - since) / HOLD_MS));
      say('Hold still…');
      if (now - since >= HOLD_MS) {
        added = true;
        add(sum.map(v => v / count), net);
        drawSteps(video, w, h, hand, probs);
        say(`Added ${best.text}. Show the next letter.`);
      }
    } catch (err) { stop(); explain(err); }
  };
  step();
}

/* ---------- photos and samples ---------- */
const pause = ms => new Promise(r => setTimeout(r, ms));

async function readPictures(urls, network, wait) {
  const mine = ++job;
  read = []; showText(); showGuess(null); ring(0);
  $('empty').hidden = true; $('scan').hidden = false;
  say('Loading the hand detector…');
  let missed = 0;
  try {
    const d = await detector('IMAGE');
    for (const [i, url] of urls.entries()) {
      const img = new Image();
      img.src = url;
      await img.decode().catch(() => { throw new Error(`Picture ${i + 1} could not be opened. Use a JPG or PNG file.`); });
      if (mine !== job) return;
      const w = img.naturalWidth, h = img.naturalHeight;
      drawFrame(img, w, h, null);
      say(`Reading picture ${i + 1} of ${urls.length}…`);
      await pause(wait);
      if (mine !== job) return;
      const hand = readHand(d.detect(img), w, h);
      if (!hand) { missed++; showGuess(null); continue; }
      const probs = network.probabilities(hand.vector), best = showGuess(probs, network);
      drawFrame(img, w, h, hand, best);
      drawSteps(img, w, h, hand, probs);
      ring(1);
      add(probs, network);
      await pause(wait);
      if (mine !== job) return;
    }
    say(missed ? `Finished. No hand was found in ${missed} of ${urls.length} pictures.` : 'Finished.');
  } catch (err) {
    if (mine === job) explain(err);
  } finally {
    if (mine === job) $('scan').hidden = true;
  }
}

/* ---------- modes ---------- */
function stop() {
  job++;
  cancelAnimationFrame(frameId);
  stream?.getTracks().forEach(t => t.stop());
  stream = null;
  $('video').srcObject = null;
  $('camera-button').textContent = 'Start camera';
  $('scan').hidden = true;
  ctx.clearRect(0, 0, view.width, view.height);
  $('empty').hidden = false;
  showGuess(null); ring(0); say('');
}
function setMode(next) {
  stop();
  mode = next;
  read = []; showText();
  document.querySelectorAll('[data-mode]').forEach(b => {
    const on = b.dataset.mode === mode;
    b.setAttribute('aria-selected', on);
    b.tabIndex = on ? 0 : -1;
    if (on) $('stage').setAttribute('aria-labelledby', b.id);
  });
  document.querySelectorAll('[data-for]').forEach(c => { c.hidden = c.dataset.for !== mode; });
  $('empty').textContent = {
    camera: 'Press Start camera and show one hand.',
    photo: 'Choose photos of hand signs, or drop them here.',
    sample: 'Pick a word and press Read this word.',
  }[mode];
}
const readSample = () => {
  const word = lexicon.find(w => w.word === $('word').value);
  return readPictures(word.letters.map(id => `assets/samples/${id}.jpg`), unseenNet, 550);
};
async function readFiles(list) {
  const files = [...list].filter(f => f.type.startsWith('image/')).sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));
  if (!files.length) { say('Those files are not pictures. Use JPG or PNG.', true); return; }
  const urls = files.map(f => URL.createObjectURL(f));
  await readPictures(urls, net, 350);
  urls.forEach(u => URL.revokeObjectURL(u));
}

/* ---------- static parts ---------- */
function drawChart() {
  $('chart').replaceChildren(...net.labels.map(l => {
    const card = document.createElement('div'), m = metrics.per_letter[l.id];
    card.className = 'card';
    card.innerHTML = `<canvas width="200" height="200" role="img"></canvas><b lang="ne"></b><small>${Math.round(m.top1 * 100)}% of ${m.n}</small>`;
    card.querySelector('b').textContent = l.text;
    card.querySelector('canvas').setAttribute('aria-label', `Hand shape for ${l.text}`);
    drawVector(card.querySelector('canvas'), samples.average[l.id], 5);
    return card;
  }));
}
function drawStats() {
  const pct = v => `${Math.round(v * 100)}%`, nn = metrics.models['Neural network'];
  const items = [
    [pct(nn.top1), `of letters right at the first guess, for signers not seen in training (${metrics.signers} signers, ${metrics.samples} hand poses)`],
    [pct(nn.top3), 'of letters in the top three guesses, same test'],
    [pct(metrics.video.top1), `right at the first guess when starting from raw video (${metrics.video.clips} clips, 3 signers)`],
    [pct(metrics.words.raw_exact), `of words read with no mistake before the word list. With the ${metrics.words.lexicon_size}-word list, every test word was recovered`],
  ];
  $('stats').replaceChildren(...items.map(([n, text]) => {
    const div = document.createElement('div');
    div.className = 'stat';
    div.innerHTML = '<b></b><span></span>';
    div.firstChild.textContent = n; div.lastChild.textContent = text;
    return div;
  }));
}
$('rays').innerHTML = Array.from({ length: 24 }, (_, i) =>
  `<path d="M1010 250 990 -650h40Z" fill="${i % 2 ? '#FFB800' : '#FF7A00'}" transform="rotate(${i * 15} 1010 250)"/>`).join('');

/* ---------- start ---------- */
async function main() {
  let unseen, full;
  [full, unseen, lexicon, samples, metrics] = await Promise.all(
    ['model.json', 'model_unseen.json', 'lexicon.json', 'samples.json', 'metrics.json'].map(json));
  net = new Network(full);
  unseenNet = new Network(unseen);
  await document.fonts.load('40px Yatra', 'क');

  for (const [kind, title] of [['place', 'Places'], ['name', 'Names']]) {
    const group = document.createElement('optgroup');
    group.label = title;
    for (const w of lexicon.filter(x => x.kind === kind)) group.append(new Option(w.word, w.word));
    $('word').append(group);
  }
  $('word').value = 'नेपाल';
  drawChart(); drawStats(); setMode('sample');

  const tabs = [...document.querySelectorAll('[data-mode]')];
  tabs.forEach((b, i) => {
    b.addEventListener('click', () => setMode(b.dataset.mode));
    b.addEventListener('keydown', e => {
      const move = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
      if (move) { const t = tabs[(i + move + tabs.length) % tabs.length]; t.focus(); setMode(t.dataset.mode); }
    });
  });
  document.querySelectorAll('[data-go]').forEach(b => b.addEventListener('click', () => {
    setMode(b.dataset.go);
    $('reader').scrollIntoView();
    if (b.dataset.go === 'camera') startCamera(); else readSample();
  }));
  $('camera-button').addEventListener('click', () => (stream ? stop() : startCamera()));
  $('sample-button').addEventListener('click', readSample);
  $('files').addEventListener('change', e => { const list = [...e.target.files]; e.target.value = ''; if (list.length) readFiles(list); });
  $('stage').addEventListener('dragover', e => e.preventDefault());
  $('stage').addEventListener('drop', e => { e.preventDefault(); setMode('photo'); readFiles(e.dataTransfer.files); });
  $('undo').addEventListener('click', () => { read.pop(); showText(); });
  $('clear').addEventListener('click', () => { read = []; showText(); });
  $('copy').addEventListener('click', async () => {
    try { await navigator.clipboard.writeText($('raw').textContent); say('Copied the text as read.'); }
    catch { say('The browser did not allow copying. Select the text and copy it by hand.', true); }
  });
  document.body.dataset.ready = 'yes';
}
main().catch(explain);
