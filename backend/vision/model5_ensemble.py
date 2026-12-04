"""Model 5 (11-label dual-branch ensemble) and Model 6 (glaucoma) inference definitions.

Retains SHA-256 verification on model weights and threshold JSON files while
removing legacy source-file byte-hash locks.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import timm
from timm.models.vision_transformer import checkpoint_filter_fn
import torch
from torch import nn

from .backbones import ClassificationTransform, amp_context, build_segmentation_model, file_sha256, structural_tensor


BACKBONE = "vit_base_patch14_dinov2.lvd142m"
OFFICIAL_SHA = "0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73"
LOCATOR_SHA = "bb25840047eedca5b115c3a81c9f7b8e3e73a8a0729cc6c67b9f55b1c38ef5e7"
FINAL_SELECTION_SHA = "348a6752a51cd0f2424d6fcdfa85ea1139f3594b3fb8b4ec656f7d297a753b3e"

LABELS = [
    "RVO",
    "LS",
    "DN",
    "AMD",
    "CSR",
    "OPTIC_DISC_CUPPING",
    "ODE",
    "ODP",
    "MYOPIC_FUNDUS",
    "TSLN",
    "ABNORMAL",
]
GLAUCOMA_LABELS = ["glaucoma"]

MODELS = {
    "vitb": (BACKBONE, OFFICIAL_SHA),
    "vitl": (
        "vit_large_patch14_dinov2.lvd142m",
        "d5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428",
    ),
}
GROUP_WIDTHS = (2, 3, 3, 2, 1)
DISC_GROUP = 2

TRANSFORM_CONFIG = {
    "model": {"name": BACKBONE, "img_size": 392, "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
    "preprocessing": {"mode": "stretch"},
    "augmentation": {
        "horizontal_flip": 0.5,
        "rotation_degrees": 10,
        "color_jitter": 0.1,
        "resize_before_augmentation": False,
    },
}

ROI_POLICY = dict(
    id="disc_lcc8_square2_v1",
    locator=LOCATOR_SHA,
    size_hw=[512, 512],
    preprocessing="native RGB, PIL bilinear stretch, original structural normalization",
    precision="fp32, no TF32",
    labels=["optic_cup", "optic_disc"],
    disc_threshold=0.5,
    connectivity=8,
    min_component_pixels=16,
    largest_tie="topmost then leftmost first foreground pixel",
    crop="square at native disc-box center, side ceil(2*max(native box dimensions)); "
    "clamp size to shorter native axis, translate inside image",
    fallback="whole frame on nonfinite logits, empty/tiny disc, or disc larger than feasible square",
    coordinates="integer native XYXY, right and bottom exclusive",
)
ROI_POLICY_SHA = hashlib.sha256(json.dumps(ROI_POLICY, sort_keys=True).encode()).hexdigest()

MEMBERS = (
    ("global_vitl", "large_full", "vitl", False, "4e70ad8472711a718e49784d8f5ab753ef00e97b5771379eed8c0706a391d4a2"),
    ("dual_vitb", "base_disc", "vitb", True, "7f492c02278ee95983b582e5a36b4ea17708c7df04111ead173a14039425db2b"),
)


def _require(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def pinned_json(path: Path, expected_sha256: str) -> dict:
    _require(file_sha256(path) == expected_sha256, f"SHA-256 differs for {path}")
    return json.loads(path.read_bytes())


def largest_component(mask: np.ndarray):
    """Get largest 8-connected foreground bbox without a SciPy dependency."""
    height, width = mask.shape
    stride = width + 2
    ordered = np.flatnonzero(np.pad(mask, 1).ravel()).tolist()
    remaining = set(ordered)
    best = None
    best_area = 0
    offsets = (-stride - 1, -stride, -stride + 1, -1, 1, stride - 1, stride, stride + 1)
    for seed in ordered:
        if seed not in remaining:
            continue
        remaining.remove(seed)
        pending = [seed]
        left = width + 1
        top = height + 1
        right = bottom = area = 0
        while pending:
            pos = pending.pop()
            y, x = divmod(pos, stride)
            left, top, right, bottom = min(left, x), min(top, y), max(right, x), max(bottom, y)
            area += 1
            for offset in offsets:
                neighbor = pos + offset
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    pending.append(neighbor)
        if area > best_area:
            best_area, best = area, (left - 1, top - 1, right, bottom)
    return best, best_area


def disc_window(disc_mask: np.ndarray, source_size_wh: tuple[int, int]):
    box, area = largest_component(disc_mask)
    details = {"component_pixels": area, "disc_bbox_model_xyxy": box}
    if box is None or area < ROI_POLICY["min_component_pixels"]:
        return None, ("empty_disc" if box is None else "tiny_disc"), details
    width, height = source_size_wh
    mh, mw = disc_mask.shape
    x0, y0, x1, y1 = box
    x0, x1 = x0 * width / mw, x1 * width / mw
    y0, y1 = y0 * height / mh, y1 * height / mh
    diameter = max(x1 - x0, y1 - y0)
    side = min(math.ceil(2 * diameter), width, height)
    if math.ceil(x1) - math.floor(x0) > side or math.ceil(y1) - math.floor(y0) > side:
        return None, "disc_larger_than_feasible_square", details
    left = min(max(0, math.floor((x0 + x1 - side) / 2)), width - side)
    top = min(max(0, math.floor((y0 + y1 - side) / 2)), height - side)
    left = min(max(left, math.ceil(x1) - side), math.floor(x0))
    top = min(max(top, math.ceil(y1) - side), math.floor(y0))
    return [left, top, left + side, top + side], None, details


def load_disc_locator(path: Path, device: torch.device):
    with path.open("rb") as stream:
        sha = hashlib.sha256()
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            sha.update(block)
        if sha.hexdigest() != LOCATOR_SHA:
            raise ValueError("Archive U-Net weight hash mismatch")
        stream.seek(0)
        checkpoint = torch.load(stream, map_location="cpu", weights_only=False)
    cfg = checkpoint["config"]
    if (
        cfg["kind"] != "segmentation"
        or cfg["labels"] != ROI_POLICY["labels"]
        or cfg["model"]["img_size"] != 512
        or cfg["model"]["name"] != "unet"
    ):
        raise ValueError("Archive U-Net channels or geometry mismatch")
    model = build_segmentation_model(cfg, pretrained=False)
    model.load_state_dict(checkpoint["model"], strict=True)
    del checkpoint
    gc.collect()
    return model.to(device).requires_grad_(False).eval(), cfg


class ScreeningModel(nn.Module):
    def __init__(self, task: str, weights: Path):
        super().__init__()
        self.backbone = timm.create_model(BACKBONE, pretrained=False, img_size=392, num_classes=0)
        official = torch.load(weights, map_location="cpu", weights_only=True)
        self.backbone.load_state_dict(checkpoint_filter_fn(official, self.backbone), strict=True)
        self.dropout = nn.Dropout(0.1)
        widths = [2, 3, 3, 2, 1] if task == "grouped" else [1]
        self.heads = nn.ModuleList(nn.Linear(self.backbone.num_features, w) for w in widths)

    def forward(self, x):
        features = self.dropout(self.backbone(x))
        return torch.cat([head(features) for head in self.heads], dim=1)


class RestoredGroupedModel(nn.Module):
    """Inference-only dual-branch Model 5 architecture."""

    def __init__(self, arch: str, use_roi: bool):
        super().__init__()
        self.backbone = timm.create_model(MODELS[arch][0], pretrained=False, img_size=392, num_classes=0)
        self.use_roi = use_roi
        self.dropout = nn.Dropout(0.1)
        dim = self.backbone.num_features
        self.heads = nn.ModuleList(
            nn.Linear(2 * dim if i == DISC_GROUP and use_roi else dim, w) for i, w in enumerate(GROUP_WIDTHS)
        )

    def forward(self, x):
        if not self.use_roi:
            features = self.dropout(self.backbone(x))
            return torch.cat([head(features) for head in self.heads], dim=1)
        global_features = self.dropout(self.backbone(x[:, 0]))
        local_features = self.dropout(self.backbone(x[:, 1]))
        disc_features = torch.cat((global_features, local_features), dim=1)
        return torch.cat(
            [head(disc_features if i == DISC_GROUP else global_features) for i, head in enumerate(self.heads)],
            dim=1,
        )


class Model5Ensemble:
    """Fingerprint-verified Model 5 (global ViT-L + dual-view ViT-B) ensemble."""

    def __init__(self, run_dir: Path, locator_path: Path, device):
        self.run = Path(run_dir)
        self.device = torch.device(device)
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        self.final = pinned_json(self.run / "final_selection.json", FINAL_SELECTION_SHA)
        self.selection = pinned_json(self.run / "ensemble/selection.json", self.final["four_way_selection_sha256"])
        _require(
            self.final["selected"] == self.selection["winner"] == "mean_probability"
            and self.selection["ensemble_selected"],
            "Wrong selected winner",
        )
        self.recipe_sha = self.selection["ensemble_recipe_sha256"]
        self.threshold_sha = self.selection["ensemble_threshold_lock_sha256"]
        self.recipe = pinned_json(self.run / "ensemble/ensemble_recipe.json", self.recipe_sha)
        self.lock = pinned_json(self.run / "ensemble/thresholds.json", self.threshold_sha)
        _require(
            self.recipe["operation"] == "mean of two post-sigmoid probability vectors in float64"
            and self.lock["checkpoint_sha256"] == self.recipe_sha
            and self.recipe["labels"] == self.lock["labels"] == LABELS,
            "Ensemble transform, thresholds or label order differ",
        )
        members = {m["role"]: m for m in self.recipe["members"]}
        self.arms = {}
        for role, dirname, arch, roi, runsha in MEMBERS:
            member = members[role]
            where = self.run / dirname
            ck = where / "best.pt"
            cfg = pinned_json(where / "run.json", runsha)
            _require(
                member["weight"] == 0.5
                and file_sha256(ck) == member["checkpoint_sha256"]
                and member["locator_sha256"] == (LOCATOR_SHA if roi else None),
                "Member weights or locator identity differ",
            )
            done = json.loads((where / "complete.json").read_bytes())
            state = torch.load(ck, map_location="cpu", weights_only=True, mmap=True)
            ident = state["identity"]
            _require(
                state["labels"] == cfg["labels"] == LABELS
                and state["epoch"] == done["best_epoch"]
                and state["best_validation_macro_ap"] == done["best_validation_macro_ap"]
                and done["checkpoint_sha256"] == member["checkpoint_sha256"]
                and ident["image_size"] == 392
                and ident["input_mode"] == ("global_disc_roi" if roi else "global")
                and ident["backbone"] == MODELS[arch][0]
                and (not roi or ident["roi_policy_sha256"] == ROI_POLICY_SHA),
                "Incorrect checkpoint identity",
            )
            net = RestoredGroupedModel(arch, roi)
            net.load_state_dict(state["model"], strict=True)
            precision = state["settings"]["precision"] if self.device.type == "cuda" else "none"
            self.arms[role] = (
                net.to(self.device).eval().requires_grad_(False),
                ClassificationTransform(cfg["transform"], training=False),
                precision,
            )
            del state
        self.locator, self.locator_cfg = load_disc_locator(locator_path, self.device)

    @torch.inference_mode()
    def score_image(self, image: Image.Image) -> dict:
        locator_input = structural_tensor(
            image.resize((512, 512), Image.Resampling.BILINEAR),
            self.locator_cfg,
        )[None].to(self.device)
        location = self.locator(locator_input)
        _require(tuple(location.shape) == (1, 2, 512, 512), "Wrong locator geometry")
        if torch.isfinite(location).all().item():
            mask = location[0, 1].sigmoid().ge(ROI_POLICY["disc_threshold"]).cpu().numpy()
            bbox, reason, _ = disc_window(mask, image.size)
        else:
            bbox, reason = None, "nonfinite_logits"
        members = {}
        for role, _, _, roi, _ in MEMBERS:
            net, transform, precision = self.arms[role]
            whole = transform(image)
            x = torch.stack((whole, transform(image.crop(bbox)) if bbox else whole)) if roi else whole
            with amp_context(self.device, precision):
                logits = net(x.unsqueeze(0).to(self.device)).float()[0]
            _require(logits.shape == (11,) and torch.isfinite(logits).all().item(), "Invalid classification logits")
            members[role] = logits.sigmoid().cpu().tolist()
        p = (np.asarray(members["global_vitl"], dtype=np.float64) + np.asarray(members["dual_vitb"], dtype=np.float64)) / 2
        t = [self.lock["per_label"][k]["threshold"] for k in LABELS]
        return dict(
            use="offline_research",
            candidate="mean_probability",
            labels=LABELS,
            source_size_wh=list(image.size),
            member_probabilities=members,
            probabilities=p.tolist(),
            thresholds=t,
            decisions=[None if v is None else int(x >= v) for x, v in zip(p, t)],
            bbox_xyxy=bbox,
            locator_fallback=reason,
            locator_sha256=LOCATOR_SHA,
            roi_policy_sha256=ROI_POLICY_SHA,
            recipe_sha256=self.recipe_sha,
            threshold_sha256=self.threshold_sha,
            final_selection_sha256=FINAL_SELECTION_SHA,
        )
