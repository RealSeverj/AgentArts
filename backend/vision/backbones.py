"""Lightweight model architectures and image tensor transforms for local fundus inference."""
from __future__ import annotations

from contextlib import nullcontext
import hashlib
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from .fundus_preprocessing import apply_preprocessing, preprocessing_spec


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def amp_context(device: torch.device, precision: str):
    if device.type != "cuda" or precision == "none":
        return nullcontext()
    return torch.autocast("cuda", dtype=torch.float16 if precision == "fp16" else torch.bfloat16)


def _size_pair(size: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(size, int):
        height, width = size, size
    elif isinstance(size, (tuple, list)) and len(size) == 2:
        height, width = size
    else:
        raise ValueError("size must be a positive int or a (height, width) pair")
    if not isinstance(height, int) or not isinstance(width, int) or min(height, width) <= 0:
        raise ValueError("Image dimensions must be positive integers")
    return height, width


class ResizeToTensor:
    """Resize RGB image to float32 CHW tensor in [0, 1] with optional channel normalization."""

    def __init__(
        self,
        size: int | tuple[int, int] = 384,
        mean: Sequence[float] | None = None,
        std: Sequence[float] | None = None,
    ):
        self.height, self.width = _size_pair(size)
        if (mean is None) != (std is None):
            raise ValueError("Supply mean and std together, or neither")
        if mean is not None and (len(mean) != 3 or len(std) != 3 or any(float(s) <= 0 for s in std)):
            raise ValueError("mean/std must contain three channels; std values must be positive")
        self.mean = tuple(float(x) for x in mean) if mean is not None else None
        self.std = tuple(float(x) for x in std) if std is not None else None

    def __call__(self, image: Image.Image) -> torch.Tensor:
        rgb = image.convert("RGB").resize((self.width, self.height), resample=Image.Resampling.BILINEAR)
        tensor = torch.frombuffer(bytearray(rgb.tobytes()), dtype=torch.uint8)
        tensor = tensor.reshape(self.height, self.width, 3).permute(2, 0, 1).contiguous()
        tensor = tensor.to(dtype=torch.float32).div_(255.0)
        if self.mean is not None:
            mean = tensor.new_tensor(self.mean).view(3, 1, 1)
            std = tensor.new_tensor(self.std).view(3, 1, 1)
            tensor = (tensor - mean) / std
        return tensor


def _normalization(config: dict):
    model = config.get("model", {})
    mean, std = model.get("mean"), model.get("std")
    if (mean is None) != (std is None):
        raise ValueError("model.mean and model.std must be supplied together")
    if mean is None:
        if model.get("name", "tiny_cnn") == "tiny_cnn":
            mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        else:
            import timm

            pretrained = timm.models.get_pretrained_cfg(model["name"])
            if pretrained is None:
                raise ValueError("No model preprocessing metadata; configure model.mean and model.std explicitly")
            mean, std = pretrained.mean, pretrained.std
    return mean, std


class ClassificationTransform:
    """Deterministic inference transform matching training preprocessing geometry."""

    def __init__(self, config: dict, training: bool = False, input_preprocessed: bool = False):
        model = config.get("model", {})
        mean, std = _normalization(config)
        self.tensor = ResizeToTensor(model.get("img_size", 384), mean=mean, std=std)
        self.training = training
        self.preprocessing = preprocessing_spec(config)
        self.input_preprocessed = input_preprocessed

    def __call__(self, image: Image.Image) -> torch.Tensor:
        if self.preprocessing["mode"] != "stretch" and not self.input_preprocessed:
            image = apply_preprocessing(image, (self.tensor.width, self.tensor.height), self.preprocessing)
        return self.tensor(image)


def structural_tensor(image: Image.Image, config: dict, normalize: bool = True) -> torch.Tensor:
    array = np.asarray(image, dtype=np.uint8).copy()
    result = torch.from_numpy(array).permute(2, 0, 1).float().div_(255)
    if normalize:
        model = config.get("model", {})
        mean, std = model.get("mean") or [0.0, 0.0, 0.0], model.get("std") or [1.0, 1.0, 1.0]
        if len(mean) != 3 or len(std) != 3 or min(std) <= 0:
            raise ValueError("model.mean/std must be three channels with positive std")
        result = (result - result.new_tensor(mean)[:, None, None]) / result.new_tensor(std)[:, None, None]
    return result


class TinyBackbone(nn.Module):
    num_features = 64

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )

    def forward(self, images):
        return self.features(images)


class SharedViewClassifier(nn.Module):
    def __init__(self, backbone, num_outputs: int, dropout: float = 0.0):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(backbone.num_features, num_outputs))

    def forward(self, images):
        if images.ndim == 5:
            batch, views = images.shape[:2]
            features = self.backbone(images.flatten(0, 1))
            features = features.reshape(batch, views, -1).mean(dim=1)
        elif images.ndim == 4:
            features = self.backbone(images)
        else:
            raise ValueError("Expected BCHW or BVCHW image tensor")
        return self.head(features)


def build_classification_model(config: dict, pretrained: bool = False):
    model = config.get("model", {})
    if model.get("name", "tiny_cnn") == "tiny_cnn":
        backbone = TinyBackbone()
    else:
        import timm

        kwargs = dict(model.get("kwargs", {}))
        if "img_size" not in kwargs and "img_size" in model:
            if any(token in model["name"].lower() for token in ("vit", "deit", "beit", "eva")):
                kwargs["img_size"] = model["img_size"]
        backbone = timm.create_model(
            model["name"],
            pretrained=bool(pretrained and model.get("pretrained", True)),
            num_classes=0,
            **kwargs,
        )
    outputs = int(config["num_classes"]) if config["kind"] == "multiclass" else len(config["labels"])
    return SharedViewClassifier(backbone, outputs, float(model.get("dropout", 0.0)))


class ConvBlock(nn.Sequential):
    def __init__(self, input_channels: int, output_channels: int):
        groups = min(8, output_channels)
        while output_channels % groups:
            groups -= 1
        super().__init__(
            nn.Conv2d(input_channels, output_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, output_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(output_channels, output_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, output_channels),
            nn.SiLU(inplace=True),
        )


class UNet(nn.Module):
    """Four-level U-Net with GroupNorm for optic disc/cup segmentation."""

    def __init__(self, classes: int, base: int = 32):
        super().__init__()
        widths = [base * (2**i) for i in range(5)]
        self.encoders = nn.ModuleList([ConvBlock(3 if i == 0 else widths[i - 1], c) for i, c in enumerate(widths)])
        self.decoders = nn.ModuleList([ConvBlock(widths[i + 1] + widths[i], widths[i]) for i in range(3, -1, -1)])
        self.head = nn.Conv2d(base, classes, 1)

    def forward(self, image):
        skips = []
        for i, encoder in enumerate(self.encoders):
            image = encoder(image if i == 0 else F.max_pool2d(image, 2))
            skips.append(image)
        for decoder, skip in zip(self.decoders, reversed(skips[:-1])):
            image = decoder(
                torch.cat([F.interpolate(image, size=skip.shape[-2:], mode="bilinear", align_corners=False), skip], 1)
            )
        return self.head(image)


def build_segmentation_model(config: dict, pretrained: bool = False):
    model_cfg = config.get("model", {})
    if config.get("kind") != "segmentation" or model_cfg.get("name", "unet") != "unet":
        raise ValueError("Segmentation currently supports model.name=unet")
    return UNet(len(config["labels"]), int(model_cfg.get("base_channels", 32)))
