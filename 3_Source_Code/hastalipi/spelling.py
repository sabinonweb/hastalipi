"""The "post-processing" step of an OCR system: letters -> written Devanagari -> dictionary word."""
import json
from pathlib import Path

import numpy as np

from .data import LETTERS, LETTER_IDS

LEXICON_FILE = Path(__file__).resolve().parents[1] / "website" / "assets" / "lexicon.json"
VOWEL_SIGNS = {"AA": "ा", "I": "ि", "II": "ी", "U": "ु", "UU": "ू", "RE": "ृ", "E": "े", "AI": "ै",
               "O": "ो", "AU": "ौ", "AM": "ं", "AH": "ः", "A": ""}
GAP_COST = 4.0      # cost of one missing or extra letter, in the same unit as -log(probability)
FLOOR = 1e-4        # a letter the network finds impossible still has a finite cost


def to_letters(word):
    """Split a written word into the letters a signer spells: भक्तपुर -> BHA KA TAA PA U RA."""
    by_text = {text: i for i, text in LETTERS.items()}
    by_sign = {sign: i for i, sign in VOWEL_SIGNS.items() if sign}
    out, i = [], 0
    while i < len(word):
        for size in (3, 2, 1):                     # conjuncts such as क्ष are one hand sign
            part = word[i:i + size]
            if len(part) == size and part in by_text:
                out.append(by_text[part])
                i += size
                break
        else:
            ch = word[i]
            if ch in by_sign:
                out.append(by_sign[ch])
            elif ch == "ँ":
                out.append("AM")                   # the alphabet has no separate sign for ँ
            elif ch != "्":                        # the halant is not signed
                raise ValueError(f"no hand sign for {ch!r} in {word!r}")
            i += 1
    return out


def to_text(letters):
    """Write signed letters as Devanagari. A vowel after a consonant becomes a vowel sign."""
    text, after_consonant = "", False
    for letter in letters:
        if letter in VOWEL_SIGNS:
            joins = after_consonant or (text and letter in ("AM", "AH"))
            text += VOWEL_SIGNS[letter] if joins else LETTERS[letter]
            after_consonant = False
        else:
            text += LETTERS[letter]
            after_consonant = True
    return text


def load_lexicon(path=LEXICON_FILE):
    return [(w["word"], w["letters"]) for w in json.loads(Path(path).read_text(encoding="utf-8"))]


def word_cost(probs, letters):
    """Edit distance in which replacing a letter costs -log(probability the network gave it)."""
    cost = -np.log(np.maximum(probs, FLOOR))
    ids = [LETTER_IDS.index(x) for x in letters]
    row = np.arange(len(ids) + 1) * GAP_COST
    for r in range(len(probs)):
        new = np.empty_like(row)
        new[0] = row[0] + GAP_COST
        for c, letter in enumerate(ids, start=1):
            new[c] = min(row[c - 1] + cost[r, letter], row[c] + GAP_COST, new[c - 1] + GAP_COST)
        row = new
    return float(row[-1])


def best_words(probs, lexicon, k=3):
    """Rank dictionary words for a sequence of letter probabilities (n_letters, 49)."""
    scored = sorted((word_cost(probs, letters), word, letters) for word, letters in lexicon)
    return [(word, letters, cost) for cost, word, letters in scored[:k]]


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, start=1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, start=1):
            prev, row[j] = row[j], min(prev + (x != y), row[j] + 1, row[j - 1] + 1)
    return row[-1]
