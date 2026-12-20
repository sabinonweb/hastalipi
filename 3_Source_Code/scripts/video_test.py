"""End-to-end test on real NSL23 video, using the same browser code as the website.

video -> 8 frames from the middle half -> MediaPipe -> network that never saw this signer -> letter

Usage:  python scripts/video_test.py FOLDER_WITH_CLIPS
The clips are the "Bright cropped" folders of S1 and S2 and the "Prepared cropped" folder of S3 from
https://doi.org/10.5281/zenodo.10478554, named SIGNER_LETTER.mov. It also needs:
pip install opencv-python-headless playwright && playwright install chromium
"""
import base64
import functools
import http.server
import json
import sys
import threading
from pathlib import Path

import cv2
import numpy as np
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hastalipi.data import LETTER_IDS, load_poses  # noqa: E402
from hastalipi.features import normalise_all  # noqa: E402
from hastalipi.model import MLP  # noqa: E402

FRAMES = 8
RENAME = {"D_SA": "D_SHA", "K_SHA": "KSHA"}      # spelling differences in the file names
DETECT = """async urls => {
  const { createDetector, readHand } = await import('/recogniser.js');
  window.detector ??= await createDetector('IMAGE');
  const out = [];
  for (const url of urls) {
    const img = new Image(); img.src = url; await img.decode();
    const hand = readHand(detector.detect(img), img.naturalWidth, img.naturalHeight, 'right');
    out.push(hand && { vector: hand.vector, label: hand.label });
  }
  return out;
}"""


def frames(path):
    video = cv2.VideoCapture(str(path))
    images = []
    while True:
        ok, image = video.read()
        if not ok:
            break
        images.append(image)
    n = len(images)
    if not n:
        raise ValueError(f"no frames in {path.name}")
    for i in np.linspace(n * 0.25, n * 0.75, FRAMES).astype(int):
        jpeg = cv2.imencode(".jpg", images[min(i, n - 1)], [cv2.IMWRITE_JPEG_QUALITY, 95])[1]
        yield "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()


def main():
    clips = sorted(Path(sys.argv[1]).glob("S*_*.mov"))
    poses, y, signers = load_poses()
    x = normalise_all(poses)
    nets = {s: MLP(seed=0).fit(x[signers != s], y[signers != s]) for s in {c.stem.split("_")[0] for c in clips}}

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(ROOT / "website"))
    handler.log_message = lambda *a: None
    http.server.SimpleHTTPRequestHandler.log_message = lambda *a: None
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    rows, labels = [], {}
    with sync_playwright() as p:
        page = p.chromium.launch().new_page()
        page.goto(f"http://127.0.0.1:{server.server_port}/recogniser.js")
        for clip in clips:
            signer, letter = clip.stem.split("_", 1)
            letter = RENAME.get(letter, letter)
            assert letter in LETTER_IDS, clip.name
            hands = [h for h in page.evaluate(DETECT, list(frames(clip))) if h]
            for h in hands:
                labels[h["label"]] = labels.get(h["label"], 0) + 1
            order = []
            if hands:
                probs = nets[signer].predict_proba(np.array([h["vector"] for h in hands])).mean(axis=0)
                order = [LETTER_IDS[i] for i in np.argsort(-probs)[:3]]
            rows.append(dict(signer=signer, letter=letter, frames_with_hand=len(hands), top3=order))
    server.shutdown()

    def score(part):
        return dict(clips=len(part), no_hand=sum(not r["top3"] for r in part),
                    top1=float(np.mean([r["top3"][:1] == [r["letter"]] for r in part])),
                    top3=float(np.mean([r["letter"] in r["top3"] for r in part])))
    result = dict(all=score(rows), per_signer={s: score([r for r in rows if r["signer"] == s]) for s in sorted(nets)},
                  handedness_labels=labels, clips=rows)
    (ROOT / "results" / "video_test.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "clips"}, indent=1))


if __name__ == "__main__":
    main()
