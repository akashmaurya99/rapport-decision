"""RAPPORT v2 model: bidirectional encoder + decision-slot readout.

Architecture (see ``docs/V2_ARCHITECTURE.md``)::

    tokens -> embedding + RoPE -> N x pre-RMSNorm blocks (MHA + SwiGLU)
           -> final RMSNorm
           -> [CLS]  -> confidence head
           -> [DEC]  -> + family embedding -> LayerNorm -> MLP
                        -> listwise choice logit
                        -> option score in [0, 1]
                        -> option binary logit (noul / risk)

The decision slot is placed *after* each option, which is the core difference
from v1 (whose readout gathered the hidden state before the option and used a
cosine similarity with one scalar gain per task).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .config import V2Config


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        normed = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed * self.weight


def _rope_tables(seq_len: int, dim: int, device: torch.device) -> tuple[Tensor, Tensor]:
    inv_freq = 1.0 / (10_000.0 ** (torch.arange(0, dim, 2, device=device).float() / dim))
    freqs = torch.outer(torch.arange(seq_len, device=device).float(), inv_freq)
    cos = torch.cos(freqs).repeat_interleave(2, dim=-1)
    sin = torch.sin(freqs).repeat_interleave(2, dim=-1)
    return cos, sin


def _apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """x: [B, H, T, D]; cos/sin: [T, D]."""
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    rotated = torch.stack((-x2, x1), dim=-1).flatten(-2)
    return x * cos + rotated * sin


class Attention(nn.Module):
    def __init__(self, config: V2Config) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model)
        self.out = nn.Linear(config.d_model, config.d_model)
        self.dropout = config.dropout

    def forward(self, x: Tensor, attention_mask: Tensor | None) -> Tensor:
        batch, seq, dim = x.shape
        qkv = self.qkv(x).view(batch, seq, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)  # [B, H, T, Dh]
        cos, sin = _rope_tables(seq, self.head_dim, x.device)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        mask = None
        if attention_mask is not None:
            mask = attention_mask[:, None, None, :].to(torch.bool)
        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        attended = attended.transpose(1, 2).reshape(batch, seq, dim)
        return self.out(attended)


class SwiGLU(nn.Module):
    def __init__(self, config: V2Config) -> None:
        super().__init__()
        self.gate = nn.Linear(config.d_model, config.ffn_hidden)
        self.up = nn.Linear(config.d_model, config.ffn_hidden)
        self.down = nn.Linear(config.ffn_hidden, config.d_model)

    def forward(self, x: Tensor) -> Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, config: V2Config) -> None:
        super().__init__()
        self.norm_attn = RMSNorm(config.d_model)
        self.attn = Attention(config)
        self.norm_ffn = RMSNorm(config.d_model)
        self.ffn = SwiGLU(config)

    def forward(self, x: Tensor, attention_mask: Tensor | None) -> Tensor:
        x = x + self.attn(self.norm_attn(x), attention_mask)
        x = x + self.ffn(self.norm_ffn(x))
        return x


# ---------------------------------------------------------------------------
# Output contract
# ---------------------------------------------------------------------------


@dataclass
class V2Output:
    choice_logits: Tensor  # [B, N] listwise logits (padding = -inf)
    scores: Tensor  # [B, N] in [0, 1] (padding = 0)
    binary_logits: Tensor  # [B, N] raw logits (noul / risk)
    confidence: Tensor  # [B] in [0, 1]
    dec_hidden: Tensor  # [B, N, d] post-readout representation
    cls_hidden: Tensor  # [B, d]
    token_hidden: Tensor  # [B, T, d] final normed token states (MLM stage)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class RapportV2(nn.Module):
    def __init__(self, config: V2Config | None = None) -> None:
        super().__init__()
        self.config = config or V2Config()
        cfg = self.config
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
        self.family_embedding = nn.Embedding(cfg.num_families, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model)

        self.dec_norm = RMSNorm(cfg.d_model)
        self.dec_mlp = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        self.choice_head = nn.Linear(cfg.d_model, 1)
        self.score_head = nn.Linear(cfg.d_model, 1)
        self.binary_head = nn.Linear(cfg.d_model, 1)
        self.family_scale = nn.Parameter(torch.ones(cfg.num_families))
        self.family_bias = nn.Parameter(torch.zeros(cfg.num_families))

        self.confidence_head = nn.Sequential(
            nn.Linear(2 * cfg.d_model + 4, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, 1),
        )
        self.dropout = nn.Dropout(cfg.dropout)
        self.apply(self._init_weights)
        self._scale_residuals()

    # -- init ----------------------------------------------------------------

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()

    def _scale_residuals(self) -> None:
        scale = 1.0 / math.sqrt(2 * self.config.n_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.out.weight, mean=0.0, std=self.config.init_std * scale)
            nn.init.normal_(block.ffn.down.weight, mean=0.0, std=self.config.init_std * scale)

    # -- forward -------------------------------------------------------------

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None,
        dec_positions: Tensor,
        option_mask: Tensor,
        family_ids: Tensor,
    ) -> V2Output:
        if input_ids.dim() != 2:
            raise ValueError(f"input_ids must be [B, T], got {tuple(input_ids.shape)}")
        batch, seq = input_ids.shape
        if dec_positions.dim() != 2:
            raise ValueError("dec_positions must be [B, N]")
        if option_mask.shape != dec_positions.shape:
            raise ValueError("option_mask and dec_positions must have the same shape")
        if (dec_positions < 0).any() or (dec_positions >= seq).any():
            raise ValueError("dec_positions out of range")

        hidden = self.token_embedding(input_ids)
        hidden = self.dropout(hidden)
        for block in self.blocks:
            hidden = block(hidden, attention_mask)
        hidden = self.norm(hidden)

        width = dec_positions.shape[1]
        gather = dec_positions.unsqueeze(-1).expand(-1, -1, self.config.d_model)
        dec = hidden.gather(1, gather)
        family = self.family_embedding(family_ids.to(torch.long))
        dec = dec + family.unsqueeze(1)
        dec = self.dec_mlp(self.dec_norm(dec))
        dec = self.dropout(dec)

        scale = self.family_scale[family_ids.to(torch.long)].unsqueeze(1)
        bias = self.family_bias[family_ids.to(torch.long)].unsqueeze(1)
        choice_logits = self.choice_head(dec).squeeze(-1) * scale + bias
        scores = torch.sigmoid(self.score_head(dec).squeeze(-1))
        binary_logits = self.binary_head(dec).squeeze(-1)

        keep = option_mask.to(torch.bool)
        choice_logits = choice_logits.masked_fill(~keep, float("-inf"))
        scores = scores.masked_fill(~keep, 0.0)

        cls_hidden = hidden[:, 0]
        mask_float = keep.to(scores.dtype)
        pooled = (dec * mask_float.unsqueeze(-1)).sum(dim=1)
        pooled = pooled / mask_float.sum(dim=1, keepdim=True).clamp_min(1.0)

        probs = torch.softmax(choice_logits, dim=-1)
        top2 = torch.topk(probs, k=min(2, width), dim=-1).values
        p_max = top2[:, 0]
        margin = top2[:, 0] - top2[:, 1] if top2.shape[1] > 1 else top2[:, 0]
        entropy = -(probs.clamp_min(1e-9).log() * probs).sum(dim=-1)
        stats = torch.stack(
            (p_max, margin, entropy, mask_float.sum(-1) / 8.0), dim=-1
        )
        confidence = torch.sigmoid(
            self.confidence_head(torch.cat((cls_hidden, pooled, stats), dim=-1))
        ).squeeze(-1)

        return V2Output(
            choice_logits=choice_logits,
            scores=scores,
            binary_logits=binary_logits,
            confidence=confidence,
            dec_hidden=dec,
            cls_hidden=cls_hidden,
            token_hidden=hidden,
        )

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
