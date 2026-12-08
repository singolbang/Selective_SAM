import unittest

import numpy as np

from selective_sam.compare_variants import condition_means, intervals, scene_totals


class PairedComparisonTests(unittest.TestCase):
    def test_scene_resampling_preserves_target_weights_and_factorial_contrasts(self):
        counts = np.array([[2, 2], [1, 1]])
        base = np.array([[.3, .2], [.6, .5]])
        gains = np.array([0, .05, .02, .07])
        totals = counts[:, :, None] * (base[:, :, None] + gains)
        means = condition_means(totals.sum(axis=0), counts.sum(axis=0))
        np.testing.assert_allclose(means[:, 0], [.4, .3, .35])
        delta, low, high, _ = intervals(totals, counts, replicates=100)
        np.testing.assert_allclose(delta, [[.05, .02, .07, .03, .02, .05, 0]] * 3, atol=1e-12)
        np.testing.assert_allclose(low, high, atol=1e-12)

    def test_missing_damaged_result_is_rejected(self):
        manifest = [{"group": "s", "id": "i", "targets": [{"id": "t"}],
                     "depth_variants": [{"condition": "clean"}, {"condition": "noise"}]}]
        published = {("i", "t", "clean"): [.5, .6], ("i", "t", "noise"): [.4, .5]}
        with self.assertRaisesRegex(ValueError, "Missing paired prediction"):
            scene_totals(manifest, published, {("i", "t", "clean"): [.5, .6]})
