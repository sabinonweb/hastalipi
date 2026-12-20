# Dataset

**Source: NSL23, "Nepali Sign Language: Consonant and Vowel"**
https://doi.org/10.5281/zenodo.10478554 (630 videos, 14 signers, 49 letters, about 10 GB)

Paper: J. Sunuwar, S. Borah and A. Kharga, "NSL23 dataset for alphabets of Nepali sign language", *Data in Brief* 53,
110080, 2024. https://doi.org/10.1016/j.dib.2024.110080

Licence: Creative Commons Attribution 4.0, https://creativecommons.org/licenses/by/4.0/

## Files here

The videos are too large to include. These two files hold the hand poses taken from them, one per signer and letter.
They come from https://huggingface.co/datasets/ampixa/nsl-fingerspelling-poses (folder `banks/`, also CC BY 4.0).

| File | Poses | Signers |
|---|---|---|
| `nsl23_bank_v0.npz` | 227 | S1, S2, S7, S8, S10, S11, S12 |
| `fluent_bank_v0.npz` | 115 | S3, S4, S5, S6, S9, S13, S14 |

Each entry is named `SIGNER|LETTER` and is a (21, 2) array: x and y of 21 hand joints, with the wrist at (0, 0).

Cleaning (in `3_Source_Code/hastalipi/data.py`): `ANGA` is merged with `NGA`; five poses labelled `THH` or `THHA` are
dropped because it is unclear which letter they show. 337 poses remain.
