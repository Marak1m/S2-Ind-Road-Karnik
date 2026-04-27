"""SMP segmentation model factory.

Week 1 baseline: U-Net + ResNet-34, 4-channel input, 1-class output.
Week 3 ablations swap `encoder_name` and `arch` via the same factory.
"""

from __future__ import annotations

import segmentation_models_pytorch as smp
import torch.nn as nn


# def build_model(
#     arch: str = "Unet",
#     encoder_name: str = "resnet34",
#     encoder_weights: str | None = "imagenet",
#     in_channels: int = 4,
#     classes: int = 1,
# ) -> nn.Module:
#     """Return an SMP segmentation model.

#     arch         — "Unet", "UnetPlusPlus", "DeepLabV3Plus", etc. (any SMP arch)
#     encoder_name — "resnet34", "convnext_tiny", "mit_b1" (= SegFormer-B1), ...
#     in_channels  — 4 for B4/B3/B2/B8; 10 for full Sentinel-2 stack
#     classes      — 1 (binary road); model outputs raw logits
#     """
#     arch_cls = getattr(smp, arch, None)
#     if arch_cls is None:
#         raise ValueError(f"Unknown SMP arch: {arch}")
#     return arch_cls(
#         encoder_name=encoder_name,
#         encoder_weights=encoder_weights,
#         in_channels=in_channels,
#         classes=classes,
#     )



def build_model(
    arch: str = "Unet",
    encoder_name: str = "resnet34",
    encoder_weights: str | None = "imagenet",
    in_channels: int = 4,
    classes: int = 1,
) -> nn.Module:
    """Return an SMP segmentation model.

    arch         — "Unet", "UnetPlusPlus", "DeepLabV3Plus", "Segformer", etc.
    encoder_name — "resnet34", "tu-convnext_tiny", "tu-mit_b1", ...
    in_channels  — 3 for RGB; 4 for B4/B3/B2/B8; 10 for full Sentinel-2 stack
    classes      — 1 (binary road); model outputs raw logits
    """
    arch_cls = getattr(smp, arch, None)
    if arch_cls is None:
        raise ValueError(f"Unknown SMP arch: {arch}")

    # Segformer uses 'num_labels' instead of 'classes' in some SMP versions
    if arch.lower() == 'segformer':
        return arch_cls(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            num_labels=classes,
        )

    return arch_cls(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=classes,
    )