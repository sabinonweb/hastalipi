"""Measure the recogniser on signers it has never seen, and write results/metrics.json.

Main test: leave one signer out. Each of the 14 signers is the test set once, while the network
trains on the other 13. A random split would let the same person appear in training and test.
"""
import json
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(name, "1")      # one thread per process; the processes run in parallel

import numpy as np  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hastalipi.data import LETTER_IDS, LETTERS, load_poses  # noqa: E402
from hastalipi.features import normalise_all  # noqa: E402
from hastalipi.model import MLP  # noqa: E402
from hastalipi.spelling import best_words, edit_distance, load_lexicon  # noqa: E402

warnings.filterwarnings("ignore", message="The least populated class")   # two letters have only 2 samples
SEEDS = (0, 1, 2)
POSES, Y, SIGNERS = load_poses()
X = normalise_all(POSES)
N_CLASSES = len(LETTER_IDS)


def full_proba(model, x):
    """scikit-learn only returns the classes it saw in training; put them back into 49 columns."""
    out = np.zeros((len(x), N_CLASSES))
    out[:, model.classes_] = model.predict_proba(x)
    return out


def run_fold(job):
    """Train one model on one fold and return its probabilities for the test rows."""
    name, seed, train, test = job
    if name == "Neural network":
        return MLP(seed=seed).fit(X[train], Y[train]).predict_proba(X[test])
    if name == "Neural network, no input noise":
        return MLP(seed=seed, noise=0.0).fit(X[train], Y[train]).predict_proba(X[test])
    if name == "SVM (RBF)":
        # SVC has no reliable probabilities with about 7 samples per class, so rank by its scores.
        model = make_pipeline(StandardScaler(), SVC(C=10, decision_function_shape="ovr")).fit(X[train], Y[train])
        out = np.full((len(test), N_CLASSES), -np.inf)
        out[:, model.classes_] = model.decision_function(X[test])
        return out
    model = {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
        "Random forest": RandomForestClassifier(500, random_state=seed),
        "k-nearest neighbours": KNeighborsClassifier(5, weights="distance"),
    }[name]
    model.fit(X[train], Y[train])
    return full_proba(model, X[test])


def accuracy(scores, k):
    top = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    return float((top == Y[:, None]).any(axis=1).mean())


def signer_folds():
    return [(np.flatnonzero(SIGNERS != s), np.flatnonzero(SIGNERS == s)) for s in sorted(set(SIGNERS))]


def collect(pool, name, seed, folds):
    scores = np.full((len(Y), N_CLASSES), np.nan)
    for (_, test), part in zip(folds, pool.map(run_fold, [(name, seed, a, b) for a, b in folds])):
        scores[test] = part
    assert not np.isnan(scores).any()
    return scores


def signer_bootstrap(correct, rounds=5000):
    """95% interval that resamples whole signers, because letters by one person are not independent."""
    rng, names = np.random.default_rng(0), sorted(set(SIGNERS))
    groups = [correct[SIGNERS == s] for s in names]
    means = [np.concatenate([groups[i] for i in rng.integers(0, len(names), len(names))]).mean()
             for _ in range(rounds)]
    return [float(v) for v in np.percentile(means, [2.5, 97.5])]


def word_test(scores, lexicon, damage=None):
    """Build each dictionary word from the held letters of one unseen signer and read it back.

    damage="missed" removes one random letter, damage="extra" adds one random letter of that signer.
    """
    rng = np.random.default_rng(0)
    where = {(s, LETTER_IDS[y]): i for i, (s, y) in enumerate(zip(SIGNERS, Y))}
    raw_errors = fixed_errors = letters_total = raw_exact = fixed_exact = n = 0
    signers = set()
    for signer in sorted(set(SIGNERS)):
        for word, letters in lexicon:
            rows = [where.get((signer, x)) for x in letters]
            if None in rows:
                continue
            if damage == "missed":
                del rows[rng.integers(len(rows))]
            elif damage == "extra":
                rows.insert(rng.integers(len(rows) + 1), rng.choice(np.flatnonzero(SIGNERS == signer)))
            probs = scores[rows]
            raw = [LETTER_IDS[i] for i in probs.argmax(axis=1)]
            guess, guess_letters, _ = best_words(probs, lexicon, 1)[0]
            raw_errors += edit_distance(raw, letters)
            fixed_errors += edit_distance(guess_letters, letters)
            letters_total += len(letters)
            raw_exact += raw == letters
            fixed_exact += guess == word
            n += 1
            signers.add(signer)
    return dict(words=n, signers=sorted(signers), raw_cer=raw_errors / letters_total,
                lexicon_cer=fixed_errors / letters_total, raw_exact=raw_exact / n, lexicon_exact=fixed_exact / n)


def main():
    folds, lexicon = signer_folds(), load_lexicon()
    result = dict(samples=len(Y), letters=N_CLASSES, signers=len(set(SIGNERS)), seeds=list(SEEDS), models={})
    with ProcessPoolExecutor() as pool:
        for name in ("Neural network", "Neural network, no input noise", "SVM (RBF)", "Logistic regression",
                     "Random forest", "k-nearest neighbours"):
            seeds = SEEDS if name.startswith("Neural") or name == "Random forest" else (0,)
            runs = [collect(pool, name, s, folds) for s in seeds]
            result["models"][name] = dict(
                top1=float(np.mean([accuracy(r, 1) for r in runs])),
                top3=float(np.mean([accuracy(r, 3) for r in runs])),
                top1_per_seed=[accuracy(r, 1) for r in runs])
            print(f"{name:32} top-1 {result['models'][name]['top1']:.3f}  top-3 {result['models'][name]['top3']:.3f}")
            if name == "Neural network":
                main_runs = runs

        random_runs = []
        for seed in SEEDS:
            split = StratifiedKFold(5, shuffle=True, random_state=seed)
            random_runs.append(collect(pool, "Neural network", seed, list(split.split(X, Y))))
        result["random_split"] = dict(top1=float(np.mean([accuracy(r, 1) for r in random_runs])),
                                      top3=float(np.mean([accuracy(r, 3) for r in random_runs])))

    correct = np.mean([r.argmax(axis=1) == Y for r in main_runs], axis=0)
    result["top1_interval_95"] = signer_bootstrap(correct)
    result["per_signer"] = {s: dict(n=int((SIGNERS == s).sum()), top1=float(correct[SIGNERS == s].mean()))
                            for s in sorted(set(SIGNERS), key=lambda s: int(s[1:]))}
    result["per_letter"] = {LETTER_IDS[c]: dict(text=LETTERS[LETTER_IDS[c]], n=int((Y == c).sum()),
                                                top1=float(correct[Y == c].mean())) for c in range(N_CLASSES)}
    confusion = np.mean([np.histogram2d(Y, r.argmax(axis=1), bins=np.arange(N_CLASSES + 1) - 0.5)[0]
                         for r in main_runs], axis=0)
    pairs = [(confusion[a, b], a, b) for a in range(N_CLASSES) for b in range(N_CLASSES) if a != b and confusion[a, b]]
    result["confusions"] = [dict(true=LETTER_IDS[a], read=LETTER_IDS[b], count=float(c), of=int((Y == a).sum()))
                            for c, a, b in sorted(pairs, reverse=True)[:12]]
    words = [word_test(r, lexicon) for r in main_runs]
    result["words"] = {k: (float(np.mean([w[k] for w in words])) if k != "signers" else words[0][k]) for k in words[0]}
    result["words"]["lexicon_size"] = len(lexicon)
    for damage in ("missed", "extra"):
        result["words"][f"lexicon_exact_{damage}"] = float(np.mean(
            [word_test(r, lexicon, damage)["lexicon_exact"] for r in main_runs]))

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    np.save(out / "confusion.npy", confusion)
    print(json.dumps({k: result[k] for k in ("random_split", "top1_interval_95", "per_signer", "confusions", "words")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
