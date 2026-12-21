"""ViT policy: maze image -> optimal next action, with dense per-cell policy supervision.

Every free cell of a maze has a BFS label, so besides the CLS "where should the agent go"
head, each cell token predicts the optimal action *from that cell*. This auxiliary target
gives ~70x more supervision per image and forces the network to represent the full
shortest-path field, which the CLS readout then only has to look up at the agent cell.
"""

from __future__ import annotations

import math

import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F

from core.config import Config
from data.generator import IGNORE
from models.layers import PatchEmbedding, PositionEmbedding, TransformerBlock


def normalize_images(x: torch.Tensor) -> torch.Tensor:
    """uint8 [0, 255] (or float [0, 1]) -> float [-1, 1]."""
    if x.dtype == torch.uint8:
        return x.float().div_(127.5).sub_(1.0)
    return x * 2.0 - 1.0 if x.max() <= 1.0 and x.min() >= 0.0 else x


class MazeTransformer(L.LightningModule):
    def __init__(self, config: Config | dict):
        super().__init__()
        if isinstance(config, Config):
            config = config.to_dict()
        # plain dict -> checkpoints load with torch's safe `weights_only=True` unpickler
        self.save_hyperparameters({"config": config})
        self.config = Config.from_dict(config)
        m, d = self.config.model, self.config.data

        self.patch_embd = PatchEmbedding(d.image_size, m.patch_size, 3, m.n_embd)
        self.grid_size = self.patch_embd.grid_size
        self.cls_token = nn.Parameter(torch.randn(1, 1, m.n_embd) * 0.02)
        self.pos_embd = PositionEmbedding(self.patch_embd.num_patches, m.n_embd, self.grid_size)
        self.blocks = nn.ModuleList(
            TransformerBlock(m.n_embd, m.num_heads, m.mlp_ratio, m.dropout) for _ in range(m.num_layers)
        )
        self.ln_f = nn.LayerNorm(m.n_embd)
        self.head = nn.Linear(m.n_embd, 4)
        self.dense_head = nn.Linear(m.n_embd, 4)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        for block in self.blocks:
            nn.init.trunc_normal_(block.attn.proj.weight, std=0.02 / math.sqrt(2 * len(self.blocks)))
            nn.init.trunc_normal_(block.mlp[2].weight, std=0.02 / math.sqrt(2 * len(self.blocks)))

    # ------------------------------------------------------------------ forward
    def encode(self, x: torch.Tensor, return_attn: bool = False):
        x = self.patch_embd(normalize_images(x))
        x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), x], dim=1)
        x = self.pos_embd(x)
        attn_maps = []
        for block in self.blocks:
            if return_attn:
                x, attn = block(x, return_attn=True)
                attn_maps.append(attn)
            else:
                x = block(x)
        return self.ln_f(x), attn_maps

    def forward(self, x: torch.Tensor, return_attn: bool = False, return_policy: bool = False):
        """x: (B, 3, H, W) uint8 or float image. Returns action logits (B, 4)
        [+ attention maps] [+ dense policy logits (B, 4, N, N)]."""
        h, attn_maps = self.encode(x, return_attn)
        logits = self.head(h[:, 0])
        out = [logits]
        if return_attn:
            out.append(attn_maps)
        if return_policy:
            N = self.grid_size
            out.append(self.dense_head(h[:, 1:]).transpose(1, 2).reshape(-1, 4, N, N))
        return out[0] if len(out) == 1 else tuple(out)

    # ----------------------------------------------------------------- training
    def _shared_step(self, batch, stage: str):
        logits, policy_logits = self(batch["image"], return_policy=True)
        action = batch["action"]
        loss_cls = F.cross_entropy(logits, action, label_smoothing=self.config.training.label_smoothing)
        loss_dense = F.cross_entropy(policy_logits, batch["policy"], ignore_index=IGNORE)
        loss = loss_cls + self.config.model.dense_loss_weight * loss_dense

        with torch.no_grad():
            acc = (logits.argmax(-1) == action).float().mean()
            valid = batch["policy"] != IGNORE
            dense_acc = (policy_logits.argmax(1) == batch["policy"])[valid].float().mean()
            r, c = batch["agent"].unbind(-1)
            agent_logits = policy_logits[torch.arange(len(r), device=r.device), :, r, c]
            agent_acc = (agent_logits.argmax(-1) == action).float().mean()
        on_step = stage == "train"
        self.log_dict(
            {f"{stage}_loss": loss, f"{stage}_loss_cls": loss_cls, f"{stage}_loss_dense": loss_dense,
             f"{stage}_acc": acc, f"{stage}_dense_acc": dense_acc, f"{stage}_agent_cell_acc": agent_acc},
            on_step=on_step, on_epoch=not on_step, prog_bar=stage == "val", batch_size=len(action),
            sync_dist=not on_step,
        )
        return loss

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        self._shared_step(batch, "val")

    def test_step(self, batch, batch_idx):
        self._shared_step(batch, "test")

    def configure_optimizers(self):
        t = self.config.training
        decay, no_decay = [], []
        for name, p in self.named_parameters():
            if p.requires_grad:
                (decay if p.ndim >= 2 and "embd" not in name and "cls_token" not in name else no_decay).append(p)
        optimizer = torch.optim.AdamW(
            [{"params": decay, "weight_decay": t.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
            lr=t.lr, betas=t.betas,
        )

        def lr_lambda(step: int) -> float:
            if step < t.warmup_steps:
                return (step + 1) / max(1, t.warmup_steps)
            progress = min(1.0, (step - t.warmup_steps) / max(1, t.max_steps - t.warmup_steps))
            return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step", "frequency": 1}}
