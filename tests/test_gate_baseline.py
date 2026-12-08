import unittest

import numpy as np
import torch

from selective_sam.evaluate import aggregate
from selective_sam.gate_baseline import GateBaselineSAM, baseline_hint
from selective_sam.train_gate_baseline import WeightedTargets, training_weights


class BaselineHintTests(unittest.TestCase):
    def test_iou_gap_weights_treat_missed_gains_and_harm_symmetrically(self):
        baseline = np.array([.2, .6, .45, .5])
        fusion = np.array([.6, .2, .46, .5])
        weights = training_weights(baseline, fusion, "abs_iou_gap")
        self.assertAlmostEqual(float(weights.mean()), 1.0)
        self.assertAlmostEqual(float(weights[0]), float(weights[1]))
        self.assertAlmostEqual(float(weights[0] / weights[2]), 40.0, places=4)
        self.assertEqual(float(weights[3]), 0.0)
        mixed = training_weights(baseline, fusion, "mixed_iou_gap")
        torch.testing.assert_close(mixed, (1 + weights) / 2)
        torch.testing.assert_close(training_weights(baseline, fusion, "none"), torch.ones(4))

    def test_shuffled_targets_keep_their_weight(self):
        class Targets(list):
            baseline = np.array([0.0, 0.5, 0.8])
            fusion = np.array([0.3, 0.4, 0.8])

        targets = WeightedTargets(Targets([(0,), (1,), (2,)]), "abs_iou_gap")
        indices, weights = next(iter(torch.utils.data.DataLoader(targets, sampler=[2, 0, 1],
                                                                 batch_size=3)))
        self.assertEqual(indices.tolist(), [2, 0, 1])
        torch.testing.assert_close(weights, torch.tensor([0., 2.25, .75]))

    def test_large_mistakes_count_missed_gains_and_harmful_fusion(self):
        rows = []
        for i, (base, fusion, used) in enumerate([(.15, .65, False), (.8, .4, True), (.5, .51, False)]):
            rows.append({"target_id": i, "baseline_iou": base, "fusion_iou": fusion,
                         "adapter_used": used, "oracle_iou": max(base, fusion),
                         "selective_iou": fusion if used else base})
        self.assertEqual(aggregate(rows, "clean", 1)["errors_over_0_10"], 2)

    def test_hint_preserves_fixed_global_and_box_crop_channels(self):
        probability = np.arange(16, dtype=np.float32).reshape(4, 4) / 15
        global_hint, local_hint = baseline_hint(
            probability, [1, 1, 3, 3], (4, 4), global_size=4, local_size=2,
            margin_fraction=0, min_margin_px=0)
        np.testing.assert_array_equal(global_hint, np.arange(16, dtype=np.uint8).reshape(4, 4) * 17)
        np.testing.assert_array_equal(local_hint,
                                      np.array([[5, 6], [9, 10]], dtype=np.uint8) * 17)

    def test_mask_and_sam_feature_both_reach_gate_head(self):
        model = GateBaselineSAM()
        global_input = torch.rand(2, 7, 128, 128)
        local_input = torch.rand(2, 7, 96, 96)
        geometry = torch.rand(2, 5)
        sam_vector = torch.rand(2, 640)
        output = model(global_input, local_input, geometry, sam_vector)
        self.assertEqual(output.shape, (2,))
        output.square().mean().backward()
        self.assertGreater(float(model.global_stream.features[0].weight.grad[:, 6].abs().sum()), 0)
        self.assertGreater(float(model.local_stream.features[0].weight.grad[:, 6].abs().sum()), 0)
        self.assertGreater(float(model.head[0].weight.grad[:, -640:].abs().sum()), 0)


if __name__ == "__main__":
    unittest.main()
