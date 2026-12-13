import unittest

import numpy as np
import torch

from selective_sam.infer_baseline import SelectivePredictorBaseline
from selective_sam.zoom import box_agreement


class FakeModel:
    def __init__(self):
        self.sam = type("SAM", (), {"image_size": 1024})()
        self.device_name = "cpu"
        self.adapter_calls = 0

    def encode_rgb(self, rgb):
        return (None,)

    def segment(self, features, boxes, shape, *args, adapter_on=False):
        if adapter_on:
            self.adapter_calls += 1
        return torch.zeros((1, *shape))


class FinalInferenceRoutingTests(unittest.TestCase):
    def test_selective_zoom_restores_off_centre_box_with_or_without_depth(self):
        class ForegroundModel(FakeModel):
            def encode_rgb(self, rgb):
                self.last_shape = rgb.shape[:2]
                return (None,)

            def segment(self, features, boxes, shape, *args, adapter_on=False):
                self.last_box = boxes[0].tolist()
                self.adapter_calls += int(adapter_on)
                return torch.ones((1, *shape))

        predictor = SelectivePredictorBaseline.__new__(SelectivePredictorBaseline)
        predictor.model = ForegroundModel()
        predictor.model.sam.image_size = 32
        predictor.config = {"sam": {"device": "cpu"}}
        predictor.policy = {"mode": "on"}
        rgb = np.zeros((80, 160, 3), dtype=np.uint8)
        depth = np.ones(rgb.shape[:2], dtype=np.float32)
        valid = np.ones_like(depth, dtype=bool)
        # Touch two frame edges; retain all pixels touched by fractional coordinates.
        box = [154.5, 0, 160, 4.25]
        for inputs, used in (((None, None), False), ((depth, valid), True)):
            result = predictor.predict(rgb, *inputs, box, "selective_zoom")
            self.assertEqual(result["mode"], "selective_zoom")
            self.assertEqual(result["adapter_used"], used)
            self.assertTrue(result["zoom_selected"])
            self.assertEqual(predictor.model.last_shape, (20, 40))
            self.assertEqual(predictor.model.last_box, [34.5, 0, 40, 4.25])
            expected = np.zeros(rgb.shape[:2], dtype=np.uint8)
            expected[:5, 154:] = 1
            np.testing.assert_array_equal(result["mask"], expected)

        result = predictor.predict(rgb, None, None, [0, 0, 160, 80], "selective_zoom")
        self.assertEqual(predictor.model.last_shape, (80, 160))
        self.assertFalse(result["zoom_selected"])
        self.assertTrue(result["mask"].all())
        with self.assertRaises(ValueError):
            predictor.predict(rgb, None, None, [-4, 0, 10, 10], "selective_zoom")

    def test_zoom_keeps_better_full_frame_and_handles_empty_predictions(self):
        predictor = SelectivePredictorBaseline.__new__(SelectivePredictorBaseline)
        rgb = np.zeros((20, 20, 3), dtype=np.uint8)
        box = [8, 8, 12, 12]
        original = np.zeros((20, 20), dtype=np.uint8)
        original[7:12, 8:12] = 1
        empty = np.zeros((12, 12), dtype=np.uint8)
        self.assertEqual(box_agreement(empty, box), 0)
        self.assertAlmostEqual(box_agreement(original, box), 4 / 5)
        predictor._predict_view = lambda *args: {"mask": empty, "adapter_used": True}
        result = predictor._select_zoom(rgb, None, None, box, {"mask": original, "adapter_used": False},
                                        (4, 4, 16, 16))
        self.assertFalse(result["zoom_selected"])
        self.assertFalse(result["adapter_used"])
        self.assertEqual(result["mask"].sum(), 16)

    def test_baseline_hint_reuses_off_mask_and_only_runs_adapter_for_on(self):
        class HintModel(FakeModel):
            def __init__(self):
                super().__init__()
                self.encode_calls = 0
                self.segment_calls = 0

            def encode_rgb(self, rgb):
                self.encode_calls += 1
                return (torch.empty(0), torch.ones((1, 64, 4, 4)),
                        torch.ones((1, 256, 2, 2)))

            def segment(self, features, boxes, shape, *args, adapter_on=False):
                self.segment_calls += 1
                if adapter_on:
                    self.adapter_calls += 1
                return torch.zeros((1, *shape))

        predictor = SelectivePredictorBaseline.__new__(SelectivePredictorBaseline)
        predictor.config = {"sam": {"device": "cpu"}}
        predictor.gate_config = {"global_size": 8, "local_size": 8,
                                 "roi_margin_fraction": .15, "roi_min_margin_px": 1}
        predictor.model = HintModel()
        predictor.policy = {"mode": "selective", "tau": .5}
        calls = []

        def gate(*inputs):
            calls.append((inputs[0].shape, inputs[1].shape))
            return torch.tensor([-10.0])

        predictor.gate = gate
        rgb = np.zeros((16, 16, 3), dtype=np.uint8)
        depth = np.ones((16, 16), dtype=np.float32)
        valid = np.ones((16, 16), dtype=bool)
        result = predictor.predict(rgb, depth, valid, [4, 4, 12, 12])
        self.assertFalse(result["adapter_used"])
        self.assertEqual((predictor.model.encode_calls, predictor.model.segment_calls,
                          predictor.model.adapter_calls), (1, 1, 0))
        self.assertEqual(calls, [(torch.Size([1, 7, 8, 8]), torch.Size([1, 7, 8, 8]))])
        result = predictor.predict(rgb, None, None, [4, 4, 12, 12])
        self.assertFalse(result["adapter_used"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(predictor.model.segment_calls, 2)
        result = predictor.predict(rgb, depth, np.zeros_like(valid), [4, 4, 12, 12])
        self.assertFalse(result["adapter_used"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(predictor.model.segment_calls, 3)
        predictor.gate = lambda *inputs: torch.tensor([10.0])
        result = predictor.predict(rgb, depth, valid, [4, 4, 12, 12])
        self.assertTrue(result["adapter_used"])
        self.assertEqual((predictor.model.encode_calls, predictor.model.segment_calls,
                          predictor.model.adapter_calls), (4, 5, 1))


if __name__ == "__main__":
    unittest.main()
