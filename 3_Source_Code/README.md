# HastaLipi (हस्तलिपि)

A computer vision project: a website that reads the 49 letters of the Nepali Sign Language alphabet and writes them in
Devanagari. By Sabin Ranabhat (51) and Mandira Sharma (56), Kathmandu University.

## Open the website

Online: https://sabinonweb.github.io/hastalipi/

On your own computer:

You need Python 3 and a recent Chrome, Edge, Firefox or Safari. Nothing has to be installed.

```
cd 3_Source_Code
python serve.py
```

The browser opens http://127.0.0.1:8000. Do not open `index.html` by double-clicking: browsers block the camera and
the model files that way.

- **Sample word** needs no camera. Choose a word and press *Read this word*.
- **Camera**: allow the camera, turn your palm to it and hold each letter for about a second.
- **Photo**: choose one photo per letter. They are read in file-name order.

`website/` is a static site, so any HTTPS host can serve it as it is.

## Repeat the training and the results

```
pip install -r requirements.txt
python -m unittest discover tests      # data, features, gradients, spelling
python scripts/train.py                # writes the network the website uses
node tests/parity.mjs                  # optional: the browser network equals the Python network
python scripts/evaluate.py             # unseen-signer test -> results/metrics.json
python scripts/make_figures.py         # figures and numbers for the report
python scripts/publish_metrics.py      # scores for the website
```

## Files

| Path | What it does |
|---|---|
| `hastalipi/data.py` | loads the dataset and cleans its labels |
| `hastalipi/features.py` | normalises 21 hand joints into 42 numbers |
| `hastalipi/model.py` | the neural network, back-propagation and AdamW in NumPy |
| `hastalipi/spelling.py` | letters to Devanagari, and the word-list correction |
| `scripts/evaluate.py` | leave-one-signer-out test, other classifiers, word test |
| `scripts/video_test.py` | test from raw NSL23 video through the browser code |
| `scripts/make_samples.py` | cuts the website's sample photos out of NSL23 |
| `scripts/build_lexicon.py`, `scripts/make_dhaka.py` | the word list; the Dhaka patterns |
| `website/recogniser.js` | the same pipeline in JavaScript |
| `website/main.js`, `index.html`, `style.css` | the page |
| `results/` | measured scores |

## Limits

It reads letters that are held still, not fluent fingerspelling. Accuracy with a live webcam has not been measured.

## Credits

- Data: NSL23, J. Sunuwar, S. Borah and A. Kharga, CC BY 4.0, https://doi.org/10.5281/zenodo.10478554.
  The photos in `website/assets/samples/` are cropped from its videos of signer S2.
- Hand tracking: MediaPipe Tasks Vision 0.10.35 and `hand_landmarker.task`, Apache 2.0 (`website/vendor/`).
- Fonts: Modak, Yatra One, Baloo 2, SIL Open Font License (`website/fonts/`).
