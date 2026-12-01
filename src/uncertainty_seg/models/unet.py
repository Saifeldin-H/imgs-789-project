"""ResNet34 U-Net (design S2, plan step 6). No dropout in experiment 01."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import segmentation_models_pytorch as smp
import torch


def build_unet(cfg: dict[str, Any], encoder_weights: str | None = "config") -> torch.nn.Module:
    m = cfg["model"]
    weights = m.get("encoder_weights") if encoder_weights == "config" else encoder_weights
    return smp.Unet(encoder_name=m["encoder"], encoder_weights=weights,
                    decoder_channels=tuple(m["decoder_channels"]),
                    classes=m["out_channels"], activation=None)


def encoder_weights_file(encoder: str = "resnet34", weights: str = "imagenet") -> Path | None:
    """The local file from which smp 0.6.0 loads the encoder weights.

    smp 0.6.0 downloads `model.safetensors` from the Hugging Face Hub repo in its
    encoder table (resnet34: `smp-hub/resnet34.imagenet` at a pinned revision).
    `HF_HOME` changes the cache folder. Return None if the file is not cached.
    """
    from huggingface_hub import try_to_load_from_cache
    from segmentation_models_pytorch.encoders import encoders

    s = encoders[encoder]["pretrained_settings"][weights]
    p = try_to_load_from_cache(s["repo_id"], "model.safetensors", revision=s["revision"])
    return Path(p) if isinstance(p, str) else None
