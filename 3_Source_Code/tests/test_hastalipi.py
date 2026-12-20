"""Run with:  python -m unittest discover tests"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hastalipi.data import LETTER_IDS, load_poses
from hastalipi.features import normalise
from hastalipi.model import MLP, softmax
from hastalipi.spelling import best_words, edit_distance, load_lexicon, to_letters, to_text


class Data(unittest.TestCase):
    def test_every_letter_and_signer_is_present(self):
        poses, labels, signers = load_poses()
        self.assertEqual(poses.shape, (337, 21, 2))
        self.assertEqual(set(labels), set(range(49)))
        self.assertEqual(len(set(signers)), 14)


class Features(unittest.TestCase):
    def setUp(self):
        self.pose = np.random.default_rng(0).normal(size=(21, 2))

    def test_position_and_size_do_not_matter(self):
        np.testing.assert_allclose(normalise(self.pose), normalise(self.pose * 240 + [300, 90]))

    def test_left_hand_matches_mirrored_right_hand(self):
        np.testing.assert_allclose(normalise(self.pose), normalise(self.pose * [-1, 1], left_hand=True))

    def test_bad_input_is_rejected(self):
        for bad in (np.zeros((21, 2)), np.zeros((20, 2)), np.full((21, 2), np.nan)):
            with self.assertRaises(ValueError):
                normalise(bad)


class Network(unittest.TestCase):
    def test_gradients_match_finite_differences(self):
        rng = np.random.default_rng(0)
        net = MLP(5, 4, hidden=7)
        x, target = rng.normal(size=(6, 5)), softmax(rng.normal(size=(6, 4)))
        _, grad_W, grad_b = net.gradients(x, target)
        for params, grads in ((net.W, grad_W), (net.b, grad_b)):
            for p, g in zip(params, grads):
                at, eps = tuple(rng.integers(0, s) for s in p.shape), 1e-6
                p[at] += eps
                up = net.gradients(x, target)[0]
                p[at] -= 2 * eps
                down = net.gradients(x, target)[0]
                p[at] += eps
                self.assertAlmostEqual((up - down) / (2 * eps), g[at], places=6)


class Spelling(unittest.TestCase):
    def test_known_spellings(self):
        for word, letters in {"धरान": "DHAA RA AA NAA", "भक्तपुर": "BHA KA TAA PA U RA", "इलाम": "I LA AA MA",
                              "कृष्ण": "KA RE M_SHA NA", "गोरखा": "GA O RA KHA AA"}.items():
            self.assertEqual(to_letters(word), letters.split())

    def test_text_is_rebuilt_with_vowel_signs(self):
        self.assertEqual(to_text("GA O RA KHA AA".split()), "गोरखा")
        self.assertEqual(to_text("I LA AA MA".split()), "इलाम")

    def test_dictionary_repairs_a_wrong_letter(self):
        letters = to_letters("पोखरा")
        probs = np.full((len(letters), 49), 0.001)
        probs[np.arange(len(letters)), [LETTER_IDS.index(x) for x in letters]] = 0.9
        probs[1] = 0.001
        probs[1, LETTER_IDS.index("AU")] = 0.9
        self.assertEqual(best_words(probs, load_lexicon(), 1)[0][0], "पोखरा")

    def test_edit_distance(self):
        self.assertEqual(edit_distance("kitten", "sitting"), 3)


if __name__ == "__main__":
    unittest.main()
