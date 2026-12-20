"""Load the NSL23 letter poses and clean their labels.

Each bank is an .npz whose keys look like "S3|KA" (signer | letter) and whose values are
(21, 2) arrays: the x, y position of 21 hand landmarks at the moment the letter is held.
"""
from pathlib import Path

import numpy as np

DATASET_DIR = Path(__file__).resolve().parents[2] / "4_Dataset"
BANKS = ("nsl23_bank_v0.npz", "fluent_bank_v0.npz")

# The 49 letters, in dictionary order. The ids follow the NSL23 file names.
LETTERS = {
    "A": "अ", "AA": "आ", "I": "इ", "II": "ई", "U": "उ", "UU": "ऊ", "RE": "ऋ", "E": "ए", "AI": "ऐ",
    "O": "ओ", "AU": "औ", "AM": "अं", "AH": "अः",
    "KA": "क", "KHA": "ख", "GA": "ग", "GHA": "घ", "NGA": "ङ",
    "CHA": "च", "CHHA": "छ", "JA": "ज", "JHA": "झ", "YAN": "ञ",
    "TA": "ट", "THA": "ठ", "DA": "ड", "DHA": "ढ", "NA": "ण",
    "TAA": "त", "THAA": "थ", "DAA": "द", "DHAA": "ध", "NAA": "न",
    "PA": "प", "PHA": "फ", "BA": "ब", "BHA": "भ", "MA": "म",
    "YA": "य", "RA": "र", "LA": "ल", "WA": "व",
    "T_SHA": "श", "M_SHA": "ष", "D_SHA": "स", "HA": "ह",
    "KSHA": "क्ष", "TRA": "त्र", "GYA": "ज्ञ",
}
LETTER_IDS = list(LETTERS)

RENAME = {"ANGA": "NGA"}      # signer S12's spelling of the same letter
DROP = {"THH", "THHA"}        # ambiguous file names: we cannot prove which letter they are


def load_poses(dataset_dir=DATASET_DIR):
    """Return poses (n, 21, 2), labels (n,) as indexes into LETTER_IDS, and signers (n,)."""
    poses, labels, signers = [], [], []
    for bank in BANKS:
        with np.load(Path(dataset_dir) / bank) as data:
            for key in data.files:
                signer, letter = key.split("|")
                letter = RENAME.get(letter, letter)
                if letter in DROP:
                    continue
                poses.append(data[key])
                labels.append(LETTER_IDS.index(letter))   # an unknown label raises an error
                signers.append(signer)
    return np.asarray(poses, dtype=np.float64), np.asarray(labels), np.asarray(signers)
