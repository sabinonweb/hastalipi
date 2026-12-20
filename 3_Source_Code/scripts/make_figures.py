"""Draw the report's charts and write its numbers (1_Report/numbers.tex) from the measured results."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT.parent / "1_Report"
sys.path.insert(0, str(ROOT))
from hastalipi.data import LETTER_IDS, LETTERS, load_poses  # noqa: E402
from hastalipi.features import normalise_all  # noqa: E402

RED, GREY, INK = "#C8102E", "#A9A4B5", "#16121F"
font_manager.fontManager.addfont(str(REPORT / "fonts" / "NotoSansDevanagari.ttf"))
plt.rcParams.update({"font.family": ["DejaVu Sans", "Noto Sans Devanagari"], "font.size": 9, "text.color": INK,
                     "axes.edgecolor": GREY, "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none"})
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12), (9, 13),
         (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
M = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))
V = json.loads((ROOT / "results" / "video_test.json").read_text(encoding="utf-8"))


def save(fig, name):
    fig.savefig(REPORT / "figures" / f"{name}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def bars(names, values, name, size, highlight=()):
    fig, ax = plt.subplots(figsize=size)
    y = np.arange(len(names))[::-1]
    ax.barh(y, values, height=.62, color=[RED if n in highlight else GREY for n in names])
    for a, v in zip(y, values):
        ax.text(v + .8, a, f"{v:.1f}", va="center")
    ax.set_yticks(y, names)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Top-1 accuracy on unseen signers (%)")
    ax.tick_params(length=0)
    save(fig, name)


def hands():
    poses, y, _ = load_poses()
    x = normalise_all(poses)
    fig, axes = plt.subplots(5, 10, figsize=(10, 6.2))
    for ax in axes.flat:
        ax.axis("off")
    for c, ax in zip(range(len(LETTER_IDS)), axes.flat):
        hand = np.median(x[y == c], axis=0).reshape(21, 2)
        for a, b in BONES:
            ax.plot(*hand[[a, b]].T, color=RED, lw=1.6, solid_capstyle="round")
        ax.plot(*hand.T, "o", color=INK, ms=1.8)
        ax.set_aspect("equal", adjustable="datalim")
        ax.invert_yaxis()
        ax.margins(.12)
        ax.set_title(LETTERS[LETTER_IDS[c]], fontsize=14, pad=3)
    save(fig, "hands")


def confusion():
    table = np.load(ROOT / "results" / "confusion.npy")
    share = 100 * table / table.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8.4, 7.6))
    image = ax.imshow(share, cmap="Reds", vmin=0, vmax=100)
    names = [LETTERS[i] for i in LETTER_IDS]
    ax.set_xticks(range(len(names)), names, fontsize=8)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.tick_params(length=0)
    ax.set_xlabel("Letter the network read")
    ax.set_ylabel("Letter that was signed")
    fig.colorbar(image, shrink=.7, label="Share of the signed letter (%)")
    save(fig, "confusion")


def numbers():
    nn, words = M["models"]["Neural network"], M["words"]
    pc = lambda v: f"{100 * v:.1f}"  # noqa: E731
    out = dict(Samples=M["samples"], TopOne=pc(nn["top1"]), TopThree=pc(nn["top3"]),
               Low=pc(M["top1_interval_95"][0]), High=pc(M["top1_interval_95"][1]),
               SeedLow=pc(min(nn["top1_per_seed"])), SeedHigh=pc(max(nn["top1_per_seed"])),
               RandomOne=pc(M["random_split"]["top1"]), RandomThree=pc(M["random_split"]["top3"]),
               VideoClips=V["all"]["clips"], VideoOne=pc(V["all"]["top1"]), VideoThree=pc(V["all"]["top3"]),
               WordTests=int(words["words"]), Lexicon=words["lexicon_size"], RawCer=pc(words["raw_cer"]),
               RawExact=pc(words["raw_exact"]), FixedExact=pc(words["lexicon_exact"]),
               MissedExact=pc(words["lexicon_exact_missed"]), ExtraExact=pc(words["lexicon_exact_extra"]))
    lines = [f"\\newcommand{{\\n{k}}}{{{v}}}" for k, v in out.items()]
    rows = " \\\\\n".join(f"{n} & {pc(m['top1'])} & {pc(m['top3'])}" for n, m in M["models"].items())
    lines.append(f"\\newcommand{{\\ModelRows}}{{{rows} \\\\}}")
    rows = " \\\\\n".join(f"{s} & {v['clips']} & {pc(v['top1'])} & {pc(v['top3'])}" for s, v in V["per_signer"].items())
    lines.append(f"\\newcommand{{\\VideoRows}}{{{rows} \\\\}}")
    rows = " \\\\\n".join(f"\\dev{{{LETTERS[c['true']]}}} & \\dev{{{LETTERS[c['read']]}}} & {c['count']:.1f} of {c['of']}"
                          for c in M["confusions"][:8])
    lines.append(f"\\newcommand{{\\ConfusionRows}}{{{rows} \\\\}}")
    (REPORT / "numbers.tex").write_text("% Written by 3_Source_Code/scripts/make_figures.py\n" + "\n".join(lines) + "\n",
                                        encoding="utf-8")


hands()
confusion()
bars([f"{s} ({v['n']})" for s, v in M["per_signer"].items()], [100 * v["top1"] for v in M["per_signer"].values()],
     "signers", (6, 3.6), [f"{s} ({v['n']})" for s, v in M["per_signer"].items()])
numbers()
