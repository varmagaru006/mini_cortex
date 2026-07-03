# transformer_blocks.py
# Standard causal self-attention (SDPA/Flash-Attention backed) + RoPE + SwiGLU + RMSNorm.

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return norm * self.weight


def build_rope_cache(head_dim, max_seq_len, base=10000, device=None):
    """Precompute RoPE cos/sin tables. Each returned tensor has shape (max_seq_len, head_dim/2)."""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(max_seq_len, device=device).float()
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x, cos, sin):
    # x: (B, n_heads, T, head_dim)
    x1, x2 = x[..., ::2], x[..., 1::2]
    cos = cos[None, None, :x.shape[2], :]
    sin = sin[None, None, :x.shape[2], :]
    rotated = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return rotated.flatten(-2)


class CausalSelfAttention(nn.Module):
    """Full causal self-attention via F.scaled_dot_product_attention, with RoPE positions."""

    def __init__(self, embedding_dim, n_heads, dropout=0.0):
        super().__init__()
        assert embedding_dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = embedding_dim // n_heads
        self.dropout = dropout

        self.qkv = nn.Linear(embedding_dim, 3 * embedding_dim, bias=False)
        self.proj = nn.Linear(embedding_dim, embedding_dim, bias=False)

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(out)


class SwiGLU(nn.Module):
    """Gated feed-forward network (SwiGLU), the standard FFN in modern small LMs."""

    def __init__(self, embedding_dim, mult=4):
        super().__init__()
        hidden = int(embedding_dim * mult * 2 / 3)
        hidden = 32 * ((hidden + 31) // 32)  # round to a multiple of 32 for kernel efficiency
        self.gate = nn.Linear(embedding_dim, hidden, bias=False)
        self.up = nn.Linear(embedding_dim, hidden, bias=False)
        self.down = nn.Linear(hidden, embedding_dim, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    """Pre-norm transformer block: RMSNorm -> causal self-attention -> RMSNorm -> SwiGLU."""

    def __init__(self, embedding_dim, n_heads, dropout=0.0):
        super().__init__()
        self.norm1 = RMSNorm(embedding_dim)
        self.attn = CausalSelfAttention(embedding_dim, n_heads, dropout)
        self.norm2 = RMSNorm(embedding_dim)
        self.ffwd = SwiGLU(embedding_dim)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.ffwd(self.norm2(x))
        return x
