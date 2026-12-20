"""Train the networks the website uses and write them as JSON.

model.json        trained on all 14 signers; reads the camera and uploaded photos
model_unseen.json trained without signer S2; reads the S2 samples, so those hands really are unseen
samples.json      the 49 held letters of signer S2, plus the average shape of each letter for the chart
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hastalipi.data import LETTER_IDS, LETTERS, load_poses  # noqa: E402
from hastalipi.features import normalise_all  # noqa: E402
from hastalipi.model import MLP  # noqa: E402

UNSEEN = "S2"      # the only signers with all 49 letters are S1 and S2
ASSETS = ROOT / "website" / "assets"


def save(name, data):
    (ASSETS / name).write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def train(x, y, note):
    net = MLP(seed=0).fit(x, y)
    print(f"{note}: {len(y)} poses, loss {net.history[0]:.2f} -> {net.history[-1]:.2f}")
    labels = [dict(id=i, text=LETTERS[i]) for i in LETTER_IDS]
    return net, dict(note=note, labels=labels, **net.to_dict())


def main():
    poses, y, signers = load_poses()
    x = normalise_all(poses)
    keep = signers != UNSEEN
    _, full = train(x, y, "all 14 signers")
    net, partial = train(x[keep], y[keep], f"13 signers, without {UNSEEN}")
    save("model.json", full)
    save("model_unseen.json", partial)

    rows = np.flatnonzero(~keep)
    print(f"accuracy on {UNSEEN}: {(net.predict_proba(x[rows]).argmax(axis=1) == y[rows]).mean():.3f}")
    samples = {LETTER_IDS[y[r]]: np.round(x[r], 4).tolist() for r in rows}
    average = {LETTER_IDS[c]: np.round(np.median(x[y == c], axis=0), 4).tolist() for c in range(len(LETTER_IDS))}
    save("samples.json", dict(signer=UNSEEN, samples=samples, average=average))

    # A fixed case that tests/parity.mjs uses to prove JavaScript and Python give the same answer.
    save("parity.json", dict(vector=x[rows[0]].tolist(), probs=net.predict_proba(x[rows[0]])[0].tolist()))


if __name__ == "__main__":
    main()
