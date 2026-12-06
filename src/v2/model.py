"""RAPPORT v2 model: bidirectional encoder + decision-slot readout.

Architecture (see ``docs/V2_ARCHITECTURE.md``)::

    tokens -> embedding + RoPE -> N x pre-RMSNorm blocks (MHA + SwiGLU)
           -> final RMSNorm
           -> [DEC]  -> + family embedding -> LayerNorm -> MLP -> fusion
                        -> listwise choice logit
                        -> ordinal score distribution
                        -> per-option binary logit (noul / risk)

Design notes that matter for correctness:

* The decision slot comes **after** each option, so its hidden state has read
  the option (the v1 readout gathered *before* the option and used a cosine).
* Option spans are **block-isolated**: a token attends to the header block and
  its own option block only, so options cannot contaminate each other. A small
  permutation-equivariant fusion layer over the `[DEC]` vectors restores the
  listwise comparison explicitly.
* Every option span reuses the **same logical positions**, so option order does
  not change the representation (position-bias fix; NDM, arXiv 2610.25553).
* QK-norm keeps fp16 attention stable without promoting q/k to fp32.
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


_ROPE_CACHE: dict[tuple[int, int, str], tuple[Tensor, Tensor]] = {}


def _rope_tables(seq_len: int, dim: int, device: torch.device) -> tuple[Tensor, Tensor]:
    """Cos/sin tables in fp32, cached by (length, width, device).

    The cache is what stops 12 layers from rebuilding the same 768x32 table on
    every forward pass.
    """
    key = (seq_len, dim, str(device))
    cached = _ROPE_CACHE.get(key)
    if cached is not None:
        return cached
    inv_freq = 1.0 / (10_000.0 ** (torch.arange(0, dim, 2, device=device).float() / dim))
    freqs = torch.outer(torch.arange(seq_len, device=device).float(), inv_freq)
    cos = torch.cos(freqs).repeat_interleave(2, dim=-1)
    sin = torch.sin(freqs).repeat_interleave(2, dim=-1)
    _ROPE_CACHE[key] = (cos, sin)
    return cos, sin


def _apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """x: [B, H, T, D]; cos/sin: [B, T, D] (per-row logical positions)."""
    cos = cos[:, None, :, :]
    sin = sin[:, None, :, :]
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
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.dropout = config.dropout

    def forward(
        self,
        x: Tensor,
        attention_mask: Tensor | None,
        position_ids: Tensor | None,
        block_ids: Tensor | None,
    ) -> Tensor:
        batch, seq, dim = x.shape
        qkv = self.qkv(x).view(batch, seq, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)  # [B, H, T, Dh]
        q = self.q_norm(q)
        k = self.k_norm(k)

        if position_ids is None:
            position_ids = torch.arange(seq, device=x.device).unsqueeze(0).expand(batch, -1)
        # Logical positions are always < seq (the encoders renumber per row and
        # padding uses 0), so the window length is the table size. Using
        # ``position_ids.max().item()`` here forces a device sync and a graph
        # break inside torch.compile for every layer.
        max_pos = int(x.shape[1])
        cos_table, sin_table = _rope_tables(max_pos, self.head_dim, x.device)
        cos = cos_table[position_ids].to(q.dtype)
        sin = sin_table[position_ids].to(q.dtype)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        valid = (
            attention_mask.to(torch.bool)
            if attention_mask is not None
            else torch.ones((batch, seq), dtype=torch.bool, device=x.device)
        )
        if block_ids is None:
            allowed = valid[:, None, :].expand(batch, seq, seq)
        else:
            # Each token sees the header block (id 0) and its own block only.
            same = block_ids.unsqueeze(2) == block_ids.unsqueeze(1)  # [B,T,T]
            header = (block_ids == 0).unsqueeze(1)  # [B,1,T]
            allowed = (same | header) & valid.unsqueeze(1) & valid.unsqueeze(2)
        attn_mask = allowed[:, None, :, :]
        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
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
        # Recomputed instead of stored when enabled. SFT batches a 2048-token
        # scoring row; without this, activations scale with B*T and a 15 GB card
        # cannot hold batch 16. Checkpointing bounds memory to one block.
        self.gradient_checkpointing = False

    def forward(
        self,
        x: Tensor,
        attention_mask: Tensor | None,
        position_ids: Tensor | None,
        block_ids: Tensor | None,
    ) -> Tensor:
        if self.gradient_checkpointing and self.training:
            from torch.utils.checkpoint import checkpoint

            def attn_fn(hidden: Tensor) -> Tensor:
                return self.attn(self.norm_attn(hidden), attention_mask, position_ids, block_ids)

            def ffn_fn(hidden: Tensor) -> Tensor:
                return self.ffn(self.norm_ffn(hidden))

            x = x + checkpoint(attn_fn, x, use_reentrant=False)
            x = x + checkpoint(ffn_fn, x, use_reentrant=False)
            return x
        x = x + self.attn(self.norm_attn(x), attention_mask, position_ids, block_ids)
        x = x + self.ffn(self.norm_ffn(x))
        return x


# ---------------------------------------------------------------------------
# Output contract
# ---------------------------------------------------------------------------


@dataclass
class V2Output:
    choice_logits: Tensor  # [B, N] listwise logits (padding = -inf)
    scores: Tensor  # [B, N] expected level in [0, 1] (padding = 0)
    score_logits: Tensor  # [B, N, L-1] ordinal (CORAL) logits
    binary_logits: Tensor  # [B, N] raw logits (noul / risk)
    confidence: Tensor  # [B] in [0, 1] (max listwise probability)
    dec_hidden: Tensor  # [B, N, d] post-readout representation
    cls_hidden: Tensor  # [B, d]
    token_hidden: Tensor  # [B, T, d] final normed token states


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
        fusion_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_fusion_heads,
            dim_feedforward=2 * cfg.d_model,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        # Start as an identity: the fusion layer only learns to compare options.
        nn.init.zeros_(fusion_layer.self_attn.out_proj.weight)
        nn.init.zeros_(fusion_layer.self_attn.out_proj.bias)
        self.fusion = fusion_layer

        self.choice_head = nn.Linear(cfg.d_model, 1)
        self.score_head = nn.Linear(cfg.d_model, cfg.score_levels - 1)
        self.binary_head = nn.Linear(cfg.d_model, 1)
        self.dropout = nn.Dropout(cfg.dropout)
        self.apply(self._init_weights)
        self._scale_residuals()

    def enable_gradient_checkpointing(self, enabled: bool = True) -> None:
        """Trade ~30% speed for a large cut in activation memory.

        Required for SFT: a scored document can be 2048 tokens, so a batch of 16
        stores too many activations for a 15 GB T4. With checkpointing memory is
        bounded by one block instead of the whole stack.
        """
        for block in self.blocks:
            block.gradient_checkpointing = enabled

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

    # -- trunk ---------------------------------------------------------------

    def encode(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        block_ids: Tensor | None = None,
    ) -> Tensor:
        """Run the trunk only (used by the MLM pretraining stage)."""
        hidden = self.token_embedding(input_ids)
        hidden = self.dropout(hidden)
        for block in self.blocks:
            hidden = block(hidden, attention_mask, position_ids, block_ids)
        return self.norm(hidden)

    # -- forward -------------------------------------------------------------

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None,
        dec_positions: Tensor,
        option_mask: Tensor,
        family_ids: Tensor,
        position_ids: Tensor | None = None,
        block_ids: Tensor | None = None,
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

        hidden = self.encode(input_ids, attention_mask, position_ids, block_ids)

        width = dec_positions.shape[1]
        gather = dec_positions.unsqueeze(-1).expand(-1, -1, self.config.d_model)
        dec = hidden.gather(1, gather)
        family = self.family_embedding(family_ids.to(torch.long))
        dec = dec + family.unsqueeze(1)
        dec = self.dec_mlp(self.dec_norm(dec))
        dec = self.dropout(dec)

        keep = option_mask.to(torch.bool)
        if width > 0 and keep.any():
            padding = ~keep
            fused = self.fusion(dec, src_key_padding_mask=padding)
            dec = dec + fused.masked_fill(padding.unsqueeze(-1), 0.0)

        choice_logits = self.choice_head(dec).squeeze(-1)
        score_logits = self.score_head(dec)
        scores = torch.sigmoid(score_logits).sum(dim=-1) / (self.config.score_levels - 1)
        binary_logits = self.binary_head(dec).squeeze(-1)

        choice_logits = choice_logits.masked_fill(~keep, float("-inf"))
        scores = scores.masked_fill(~keep, 0.0)

        # Confidence is the calibrated max probability for listwise decisions.
        # For scoring/risk it is still returned but the consumer has better
        # family-specific signals; see Predictor.
        safe_logits = choice_logits.masked_fill(~keep, -1e4)
        probs = torch.softmax(safe_logits, dim=-1) if width else torch.zeros((batch, 0))
        confidence = probs.max(dim=-1).values if width else torch.zeros(batch)

        return V2Output(
            choice_logits=choice_logits,
            scores=scores,
            score_logits=score_logits,
            binary_logits=binary_logits,
            confidence=confidence,
            dec_hidden=dec,
            cls_hidden=hidden[:, 0],
            token_hidden=hidden,
        )

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
