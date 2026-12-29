"""Exercise LBPH with generated textures only. A camera is not required."""

import unittest

import numpy as np

from webcam import Gallery, MAX_SAMPLES, MIN_SAMPLES, SIZE, prepare


class GalleryTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.patches = [rng.integers(0, 256, SIZE, dtype=np.uint8) for _ in range(3)]
        self.gallery = Gallery(cutoff=0.01)
        for label in [1, 2]:
            for _ in range(MIN_SAMPLES):
                self.gallery.add(label, self.patches[label - 1])

    def test_crop_shape(self):
        patch = prepare(self.patches[0], (20, 30, 50, 70))
        self.assertEqual(patch.shape, SIZE)
        self.assertEqual(patch.dtype, np.uint8)

    def test_nearest_label_and_cutoff(self):
        self.gallery.train()
        for label in [1, 2]:
            predicted, distance = self.gallery.match(self.patches[label - 1])
            self.assertEqual(predicted, label)
            self.assertAlmostEqual(distance, 0)
        self.assertIsNone(self.gallery.match(self.patches[2])[0])

    def test_new_examples_require_retraining(self):
        self.gallery.train()
        self.gallery.add(3, self.patches[2])
        with self.assertRaises(ValueError):
            self.gallery.match(self.patches[0])
        with self.assertRaises(ValueError):
            self.gallery.train()

    def test_gallery_limit(self):
        for _ in range(MAX_SAMPLES):
            self.gallery.add(1, self.patches[0])
        self.assertFalse(self.gallery.add(1, self.patches[0]))
        self.assertEqual(len(self.gallery.samples[1]), MAX_SAMPLES)


if __name__ == "__main__":
    unittest.main()
