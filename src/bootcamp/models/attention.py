"""Scaled dot-product & multi-head attention (Day 1–2).

MANUAL-FIRST: implement these yourself; ask Claude for review, not the solution
(prompts/claude_no_autopilot_review.md).

Reference math:
    Attention(Q, K, V) = softmax(Q Kᵀ / sqrt(d_k)) V

Shapes (convention used across this repo):
    Q, K, V : (B, H, T, d_k)
    mask    : (B, 1, T, T) or (1, 1, T, T), additive (-inf to block)  [optional]
    output  : (B, H, T, d_k)
"""

from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def scaled_dot_product_attention(q, k, v, mask=None):
    """Compute scaled dot-product attention.

    TODO(Day 1):
      1. scores = q @ k.transpose(-2, -1) / sqrt(d_k)
      2. if mask is not None: scores = scores + mask    # additive -inf where blocked
      3. attn = softmax(scores, dim=-1)
      4. return attn @ v
    Remember: softmax over the *key* (last) dimension; keep it numerically stable.
    """
    d_k = q.size(-1)
    scores = q @ k.transpose(-2,-1) / math.sqrt(d_k)
    if mask is not None:
        scores = scores + mask
    attn = F.softmax(scores, dim = -1)
    return attn@v


def causal_mask(seq_len: int, device=None, dtype=None):
    """Return an additive causal mask of shape (1, 1, seq_len, seq_len).

    TODO(Day 1): upper-triangular (excluding diagonal) set to -inf, 0 elsewhere, so each
    position can only attend to itself and earlier positions.
    """
    mask = torch.zeros(seq_len,seq_len,device=device, dtype=dtype)
    blocked = torch.triu(torch.ones(seq_len,seq_len,device=device,dtype=bool),diagonal=1)
    mask = mask.masked_fill(blocked, float('-inf'))
    return mask.view(1,1,seq_len,seq_len)


class MultiHeadAttention(nn.Module):
    """Multi-head attention module (Day 2).

    TODO(Day 2): subclass torch.nn.Module; project to Q/K/V, split into H heads,
    apply scaled_dot_product_attention, concat heads, output projection.
    """

    def __init__(self, d_model, num_heads):
        super().__init__()

        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.q_proj = nn.Linear(d_model,d_model)
        self.k_proj = nn.Linear(d_model,d_model)
        self.v_proj = nn.Linear(d_model,d_model)
        self.out_proj = nn.Linear(d_model,d_model)
    
    def forward(self, q, k, v, mask=None): #b,t,d
        b, t, _ = q.shape

        Q = self.q_proj(q).view(b, -1, self.num_heads,self.d_k).transpose(1,2) # (B,H,T,d_k)
        K = self.k_proj(k).view(b, -1, self.num_heads,self.d_k).transpose(1,2)
        V = self.v_proj(v).view(b, -1, self.num_heads,self.d_k).transpose(1,2)

        attn_output = scaled_dot_product_attention(Q,K,V,mask=mask) # (B,H,T,d_k)
        attn_output = attn_output.transpose(1,2).contiguous().view(b,t,self.d_model)

        return self.out_proj(attn_output)




