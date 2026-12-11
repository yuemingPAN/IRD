"""Load the released IRD generator and LightningDiT texture decoder."""

from pathlib import Path

import torch
from safetensors.torch import load_file

from decoder import TextureDecoder
from model import IRD


LATENTS_STATS = Path(__file__).resolve().parent / "weights" / "latents_stats.safetensors"
VAE_FILENAME = "ldm-imagenet256-f16d32-50ep.ckpt"


def load_models(model_name, weights_dir, vae_path, device):
    with torch.device("meta"):
        model = IRD(model_name)
        decoder = TextureDecoder()
    state = load_file(str(weights_dir / f"{model_name}.safetensors"), device=str(device))
    model.load_state_dict(state, strict=True, assign=True)
    vae = torch.load(vae_path, map_location="cpu", weights_only=True)
    weights = {k: v for k, v in vae.items() if k.startswith(("decoder.", "post_quant_conv."))}
    weights.update(load_file(str(LATENTS_STATS)))
    decoder.load_state_dict(weights, strict=True, assign=True)
    return model.eval(), decoder.to(device).eval()
