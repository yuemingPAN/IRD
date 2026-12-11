"""IRD for class-conditional ImageNet 256x256 generation."""

from functools import partial
import math

import numpy as np
import torch
from torch import nn
from timm.models.vision_transformer import Block


# Width, depth per stage, attention heads, and unguided sampling steps.
MODELS = {
    "ird-s": (768, 12, 12, 256),
    "ird-b": (1152, 14, 16, 200),
    "ird-l": (1536, 16, 16, 256),
    "ird-xl": (1920, 16, 16, 325),
}


class IRD(nn.Module):
    def __init__(self, name):
        super().__init__()
        width, depth, heads, _ = MODELS[name]
        norm = partial(nn.LayerNorm, eps=1e-6)
        self.class_emb = nn.Embedding(1000, width)
        self.fake_latent = nn.Parameter(torch.empty(1, width))
        self.mask_value = nn.Parameter(torch.empty(1))
        self.z_proj = nn.Linear(48, width)
        self.semantic_condition_proj = nn.Linear(48 * 64, width, bias=False)
        self.semantic_fusion_proj = nn.Linear(2 * width, width, bias=False)
        self.z_proj_ln = norm(width)
        self.encoder_pos_embed_learned = nn.Parameter(torch.empty(1, 320, width))
        self.decoder_pos_embed_learned = nn.Parameter(torch.empty(1, 320, width))
        self.output_pos_embed = nn.Parameter(torch.empty(1, 256, width))

        def blocks():
            return nn.Sequential(*[
                Block(width, heads, mlp_ratio=4, qkv_bias=True, norm_layer=norm,
                      proj_drop=0.1, attn_drop=0.1) for _ in range(depth)
            ])

        self.encoder_blocks = blocks()
        self.encoder_norm = norm(width)
        self.decoder_embed = nn.Linear(width, width)
        self.decoder_blocks = blocks()
        self.decoder_norm = norm(width)
        self.prediction_head = nn.Sequential(
            nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, 2 * width),
            nn.GELU(), nn.Linear(2 * width, 48 * 64),
        )
        self.register_buffer("reconstruction_values", torch.empty(64))
        self.register_buffer("boundaries", torch.empty(65))

    def forward(self, tokens, mask, classes, cache):
        hidden = self.z_proj(tokens)
        if cache is None:
            condition = hidden.new_zeros(*tokens.shape[:2], 48 * 64)
        else:
            condition = (cache * mask[..., None]).flatten(-2).to(hidden.dtype)
        hidden = self.semantic_fusion_proj(torch.cat(
            [hidden, self.semantic_condition_proj(condition)], dim=-1))
        prefix = classes[:, None].expand(-1, 64, -1)
        hidden = torch.cat([prefix, hidden], dim=1) + self.encoder_pos_embed_learned
        hidden = self.encoder_norm(self.encoder_blocks(self.z_proj_ln(hidden)))
        hidden = self.decoder_embed(hidden) + self.decoder_pos_embed_learned
        hidden = self.decoder_norm(self.decoder_blocks(hidden))
        hidden = hidden[:, 64:] + self.output_pos_embed
        return self.prediction_head(hidden).reshape(-1, 256, 48, 64)

    @torch.inference_mode()
    def sample(self, labels, steps, seed, cfg=1.0, temperature=1.0):
        batch = len(labels)
        device = labels.device
        rng = np.random.default_rng(seed)
        generator = torch.Generator(device=device).manual_seed(seed)
        tokens = torch.full((batch, 256, 48), self.mask_value.item(), device=device)
        mask = torch.ones_like(tokens, dtype=torch.bool)
        orders = []
        for channels in (32, 16):
            order = np.stack([rng.permutation(256 * channels) for _ in range(batch)])
            orders.append(torch.as_tensor(order, device=device))
        classes = self.class_emb(labels)
        if cfg != 1:
            classes = torch.cat([classes, self.fake_latent.expand(batch, -1)])
        cache = None
        for step in range(steps):
            inputs = tokens if cfg == 1 else torch.cat([tokens, tokens])
            masks = mask if cfg == 1 else torch.cat([mask, mask])
            logits = self(inputs, masks, classes, cache)
            # Save each CFG branch before mixing; refresh even on empty commits.
            cache = logits.float().softmax(-1).to(logits.dtype)
            ratio = np.cos(math.pi / 2 * (step + 1) / steps)
            groups = []
            for order in orders:
                remaining = int(order.size(1) * ratio)
                group = torch.zeros_like(order, dtype=torch.bool)
                group.scatter_(1, order[:, :remaining], True)
                groups.append(group.reshape(batch, 256, -1))
            next_mask = torch.cat(groups, dim=-1)
            commit = mask & ~next_mask
            mask = next_mask
            if cfg != 1:
                remaining = mask.sum(dim=(-1, -2)).float().mean() / (256 * 48)
                scale = 1 + (cfg - 1) * (1 - remaining)
                conditional, unconditional = logits.chunk(2)
                logits = unconditional + scale * (conditional - unconditional)
            if commit.any():
                selected = logits[commit]
                if temperature == 0:
                    indices = selected.argmax(-1)
                else:
                    probs = (selected / temperature).softmax(-1)
                    indices = torch.multinomial(probs, 1, generator=generator).squeeze(-1)
                # Map the Gaussian reconstruction interval [-3,3] to [-4,4].
                tokens[commit] = (self.reconstruction_values[indices] + 3) / 6 * 8 - 4
        # Preserve the reference patch layout and AMP cast before SD-VAE decoding.
        patches = tokens.reshape(batch, 16, 16, 48, 1, 1)
        return torch.einsum("nhwcpq->nchpwq", patches).reshape(batch, 48, 16, 16)
