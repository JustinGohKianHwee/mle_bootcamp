import torch
import torch.nn as nn
from bootcamp.models.attention import MultiHeadAttention, causal_mask

def padding_attention_mask(
    attention_mask: torch.Tensor,
    *,
    dtype: torch.dtype,
) -> torch.Tensor:
    """
    Build additive padding attention mask.

    Args:
        attention_mask: (B, T), 1 for real token, 0 for PAD
        dtype: dtype of attention scores / hidden states

    Returns:
        additive_mask: (B, 1, T, T)
            0 for allowed attention
            large negative for blocked PAD keys

    Important:
        We only block PAD keys for real query rows.

        For left-padded causal sequences, PAD query rows may otherwise have all keys blocked,
        causing NaNs in softmax. PAD query outputs are zeroed later anyway.
    """
    if attention_mask.ndim != 2:
        raise ValueError(
            f"attention_mask must have shape (B, T), got {tuple(attention_mask.shape)}"
        )

    if attention_mask.dtype not in (torch.bool, torch.long, torch.int64, torch.int32):
        raise TypeError(f"attention_mask must be bool/int, got {attention_mask.dtype}")

    # (B, T)
    is_real = attention_mask.to(torch.bool)

    # real query rows: (B, 1, T, 1)
    real_query = is_real[:, None, :, None]

    # PAD key columns: (B, 1, 1, T)
    pad_key = ~is_real[:, None, None, :]

    # Only real queries should block PAD keys.
    # PAD queries are ignored/zeroed later.
    block = real_query & pad_key

    additive = torch.zeros(
        (attention_mask.shape[0], 1, attention_mask.shape[1], attention_mask.shape[1]),
        device=attention_mask.device,
        dtype=dtype,
    )

    additive = additive.masked_fill(block, torch.finfo(dtype).min)
    return additive

class FeedForward(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.gelu = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(d_ff, d_model)
    
    def forward(self, x):
        x = self.dropout(self.gelu(self.fc1(x)))
        x = self.dropout(self.fc2(x))

        return x

class TransformerEncoderBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        causal: bool = True,
    ):
        super().__init__()
        self.causal = causal
        
        self.attn = MultiHeadAttention(
            d_model=d_model,
            num_heads=num_heads
        )
        self.dropout = nn.Dropout(dropout)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = FeedForward(
            d_model = d_model,
            d_ff = d_ff,
            dropout=dropout
        )
    def forward(
    self,
    x: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
        batch_size, seq_len, d_model = x.shape

        if attention_mask is not None:
            if attention_mask.shape != (batch_size, seq_len):
                raise ValueError(
                    f"attention_mask shape {tuple(attention_mask.shape)} must match "
                    f"(B, T) = {(batch_size, seq_len)}"
                )
            attention_mask = attention_mask.to(device=x.device)

        mask = None

        if self.causal:
            mask = causal_mask(
                seq_len=seq_len,
                device=x.device,
                dtype=x.dtype,
            )

        if attention_mask is not None:
            pad_mask = padding_attention_mask(
                attention_mask,
                dtype=x.dtype,
            )
            mask = pad_mask if mask is None else mask + pad_mask

        x_norm = self.ln1(x)
        attn_out = self.attn(
            q=x_norm,
            k=x_norm,
            v=x_norm,
            mask=mask,
        )

        x = x + self.dropout(attn_out)

        # Zero PAD query positions after attention/residual.
        if attention_mask is not None:
            x = x * attention_mask.unsqueeze(-1).to(dtype=x.dtype)

        x_norm = self.ln2(x)
        x = x + self.ff(x_norm)

        # Zero again after FFN/residual.
        if attention_mask is not None:
            x = x * attention_mask.unsqueeze(-1).to(dtype=x.dtype)

        return x

class SequentialTransformerRecommender(nn.Module):
    def __init__(
        self,
        num_items: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        max_seq_len: int,
        num_layers: int = 1,
        dropout: float = 0.1,
        padding_idx: int = 0,
    ):
        super().__init__()

        self.num_items = num_items
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.padding_idx = padding_idx

        self.item_emb = nn.Embedding(num_items,d_model,padding_idx = padding_idx)
        self.pos_emb = nn.Embedding(max_seq_len,d_model)
        self.dropout = nn.Dropout(dropout)

        self.layers = nn.ModuleList(
            [TransformerEncoderBlock(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
                dropout=dropout
            ) for _ in range(num_layers)]
        )
        self.ln = nn.LayerNorm(d_model)

        self.out_proj = nn.Linear(d_model,num_items)
    def forward(
        self,
        item_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size, seq_len = item_ids.shape

        if seq_len > self.max_seq_len:
            raise ValueError("Sequence length exceeds max_seq_len")

        if attention_mask is None:
            attention_mask = (item_ids != self.padding_idx).long()
        else:
            if attention_mask.shape != item_ids.shape:
                raise ValueError(
                    f"attention_mask shape {tuple(attention_mask.shape)} must match "
                    f"item_ids shape {tuple(item_ids.shape)}"
                )
            attention_mask = attention_mask.to(device=item_ids.device)

        positions = torch.arange(seq_len, device=item_ids.device)
        positions = positions.unsqueeze(0).expand(batch_size, seq_len)

        x = self.item_emb(item_ids) + self.pos_emb(positions)
        x = self.dropout(x)

        # Important: remove positional signal from PAD positions.
        x = x * attention_mask.unsqueeze(-1).to(dtype=x.dtype)

        for block in self.layers:
            x = block(x, attention_mask=attention_mask)

        x = self.ln(x)

        # Keep PAD hidden states zero-ish after final norm? LayerNorm can reintroduce values.
        # So zero one final time.
        x = x * attention_mask.unsqueeze(-1).to(dtype=x.dtype)

        logits = self.out_proj(x)

        return logits