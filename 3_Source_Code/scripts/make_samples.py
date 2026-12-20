"""Cut the 49 sample photos of the website out of the NSL23 clips of signer S2.

The frame nearest the middle that shows a hand is used, whether it is read correctly or not, so the demo shows the real error rate.
Usage:  python scripts/make_samples.py FOLDER_WITH_CLIPS     (same folder as video_test.py)
"""
import base64
import functools
import http.server
import sys
import threading
from pathlib import Path

import cv2
import numpy as np
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from video_test import DETECT, FRAMES, RENAME, frames  # noqa: E402

BOX = "points: hand.points.map(p => [p.x, p.y])"


def main():
    out = ROOT / "website" / "assets" / "samples"
    out.mkdir(parents=True, exist_ok=True)
    http.server.SimpleHTTPRequestHandler.log_message = lambda *a: None
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(ROOT / "website"))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with sync_playwright() as p:
        page = p.chromium.launch().new_page()
        page.goto(f"http://127.0.0.1:{server.server_port}/recogniser.js")
        for clip in sorted(Path(sys.argv[1]).glob("S2_*.mov")):
            letter = clip.stem.split("_", 1)[1]
            letter = RENAME.get(letter, letter)
            urls = list(frames(clip))
            hands = page.evaluate(DETECT.replace("label: hand.label", "label: hand.label, " + BOX), urls)
            found = [i for i, hand in enumerate(hands) if hand]
            best = min(found, key=lambda i: abs(i - FRAMES // 2))
            hand, jpeg = hands[best], base64.b64decode(urls[best].split(",")[1])
            image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            h, w = image.shape[:2]
            xs, ys = [q[0] * w for q in hand["points"]], [q[1] * h for q in hand["points"]]
            cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            half = 0.95 * max(max(xs) - min(xs), max(ys) - min(ys))
            x0, x1 = int(max(0, cx - half)), int(min(w, cx + half))
            y0, y1 = int(max(0, cy - half)), int(min(h, cy + half))
            crop = image[y0:y1, x0:x1]
            scale = 360 / max(crop.shape[:2])
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
            cv2.imwrite(str(out / f"{letter}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
    server.shutdown()
    print(len(list(out.glob("*.jpg"))), "photos ->", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
