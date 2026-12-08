"""Online selector using one frozen baseline mask as an input hint."""

import json
from pathlib import Path

import numpy as np
import torch
import yaml

from .gate import gate_base, gate_input
from .gate_baseline import GateBaselineSAM, baseline_hint
from .gate_roi import roi_input
from .gate_sam import sam_box_feature_tensor
from .label_generation import load_adapter, sha256, source_sha256
from .samples import adapter_depth
from .zoom import box_agreement, place_box_mask, zoom_window


class SelectivePredictorBaseline:
    def __init__(self, config_path="configs/final.yaml", gate_config_path="configs/gate_baseline.yaml",
                 adapter_path="checkpoints/adapter_best.pt", gate_path="checkpoints/gate_best.pt",
                 policy_path="checkpoints/selection_policy.json", gate_dir=None):
        self.config = yaml.safe_load(Path(config_path).read_text())
        self.model = load_adapter(self.config, Path(adapter_path))
        self.gate_config_path = Path(gate_config_path)
        self.adapter_path = Path(adapter_path)
        self.gate_path = Path(gate_path)
        self.policy_path = Path(policy_path)
        if gate_dir is not None:
            directory = Path(gate_dir)
            self.gate_config_path = directory / "gate_config.yaml"
            self.gate_path = directory / "gate_best.pt"
            self.policy_path = directory / "selection_policy.json"
        self.gate_config = None
        self.policy = None
        self.gate = None

    def _load_gate(self):
        gate_config = yaml.safe_load(self.gate_config_path.read_text())
        saved = torch.load(self.gate_path, map_location="cpu", weights_only=False)
        if saved.get("architecture") != "GateBaselineSAM_v1":
            raise ValueError(f"Gate checkpoint architecture {saved.get('architecture')!r}; "
                             "expected 'GateBaselineSAM_v1'. Download the final baseline-hint gate checkpoint.")
        if saved.get("gate_config") != gate_config:
            raise ValueError("Baseline-hint gate config mismatch")
        gate_source_sha = source_sha256(Path("selective_sam/gate_baseline.py"))
        if saved["gate_baseline_source_sha256"] != gate_source_sha:
            raise ValueError("Baseline-hint gate source changed since training")
        policy = json.loads(self.policy_path.read_text())
        if "gate_sha256" in policy and policy["gate_sha256"] != sha256(self.gate_path):
            raise ValueError("Gate weights do not match the selection policy")
        adapter_hash = sha256(self.adapter_path)
        if (saved["adapter_sha256"] != adapter_hash or
                policy["adapter_sha256"] != adapter_hash or
                saved["sam_sha256"] != self.config["sam"]["checkpoint_sha256"] or
                policy["sam_sha256"] != self.config["sam"]["checkpoint_sha256"] or
                policy["gate_baseline_source_sha256"] != gate_source_sha or
                policy["selected_epoch"] != saved["epoch"]):
            raise ValueError("SAM, adapter, gate and policy identifiers do not match")
        if policy["mode"] not in ("off", "on", "selective"):
            raise ValueError("Unknown selection policy mode")
        gate = GateBaselineSAM().to(self.config["sam"]["device"])
        gate.load_state_dict(saved["gate"])
        gate.eval()
        self.gate_config, self.policy, self.gate = gate_config, policy, gate

    def _select_zoom(self, rgb, depth, valid, box, original, window):
        x, y, right, bottom = window
        h, w = rgb.shape[:2]
        best, origin = original, (0, 0)
        if window != (0, 0, w, h):
            score = box_agreement(original["mask"], box)
            if score < 1:
                view = np.s_[y:bottom, x:right]
                local_box = np.asarray(box) - [x, y, x, y]
                local = self._predict_view(rgb[view], depth[view] if depth is not None else None,
                                           valid[view] if valid is not None else None, local_box, "selective")
                if box_agreement(local["mask"], local_box) > score:
                    best, origin = local, (x, y)
        return {**best, "mask": place_box_mask(best["mask"], box, (h, w), origin),
                "mode": "selective_zoom", "zoom_selected": best is not original}

    def predict(self, rgb, depth, valid, box, mode="selective"):
        if mode != "selective_zoom":
            return self._predict_view(rgb, depth, valid, box, mode)
        window = zoom_window(box, rgb.shape[:2])
        original = self._predict_view(rgb, depth, valid, box, "selective")
        if depth is None or valid is None or not valid.any():
            depth, valid = None, None
        return self._select_zoom(rgb, depth, valid, box, original, window)

    def _predict_view(self, rgb, depth, valid, box, mode, features=None):
        if mode not in ("baseline", "fusion", "selective"):
            raise ValueError(mode)
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("Expected uint8 RGB H,W,3")
        available = depth is not None and valid is not None and bool(valid.any())
        if available and (depth.shape != rgb.shape[:2] or valid.shape != depth.shape):
            raise ValueError("RGB and depth are misaligned")
        if mode == "selective" and available and self.policy is None:
            self._load_gate()
        device = self.config["sam"]["device"]
        score = None
        use_adapter = False
        prompt = np.asarray([box], dtype=np.float32)
        with torch.inference_mode():
            if features is None:
                features = self.model.encode_rgb(rgb)
            forced_on = available and (mode == "fusion" or
                                        (mode == "selective" and self.policy["mode"] == "on"))
            baseline_logits = None
            # A selective decision needs this mask. Reuse it directly when OFF.
            if not forced_on:
                baseline_logits = self.model.segment(features, prompt, rgb.shape[:2])
            if forced_on:
                use_adapter = True
            elif available and mode == "selective" and self.policy["mode"] == "selective":
                global_base = gate_base(rgb, depth, valid, self.gate_config["global_size"])
                global_input = gate_input(global_base, box, rgb.shape[:2])[None].to(device)
                local_base, geometry = roi_input(
                    rgb, depth, valid, box, self.gate_config["local_size"],
                    self.gate_config["roi_margin_fraction"],
                    self.gate_config["roi_min_margin_px"])
                local_input = torch.from_numpy(local_base.astype(np.float32) / 255.0)[None].to(device)
                geometry = torch.from_numpy(geometry)[None].to(device)
                probability = torch.sigmoid(baseline_logits[0]).cpu().numpy()
                global_hint, local_hint = baseline_hint(
                    probability, box, rgb.shape[:2],
                    self.gate_config["global_size"], self.gate_config["local_size"],
                    self.gate_config["roi_margin_fraction"],
                    self.gate_config["roi_min_margin_px"])
                global_hint = torch.from_numpy(global_hint.astype(np.float32) / 255)[None, None].to(device)
                local_hint = torch.from_numpy(local_hint.astype(np.float32) / 255)[None, None].to(device)
                sam_vector = sam_box_feature_tensor(features, box, rgb.shape[:2])[None].float()
                score = float(torch.sigmoid(self.gate(
                    torch.cat((global_input, global_hint), dim=1),
                    torch.cat((local_input, local_hint), dim=1),
                    geometry, sam_vector)).item())
                use_adapter = score >= self.policy["tau"]
            if use_adapter:
                d, v = adapter_depth({"depth": depth, "valid": valid},
                                     self.model.sam.image_size, device)
                logits = self.model.segment(features, prompt, rgb.shape[:2],
                                            d, v, adapter_on=True)
            else:
                logits = baseline_logits
        return {"mask": (logits[0] > 0).cpu().numpy().astype(np.uint8),
                "gate_score": score, "adapter_used": use_adapter, "mode": mode}
