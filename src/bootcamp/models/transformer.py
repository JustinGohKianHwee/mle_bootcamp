import torch
import torch.nn as nn
from bootcamp.models.attention import MultiHeadAttention, causal_mask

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
    def forward(self,x):
        batch_size, seq_len, d_model = x.shape
        mask = None
        if self.causal:
            mask = causal_mask(
                seq_len=seq_len,
                device=x.device,
                dtype=x.dtype
            )
        x_norm = self.ln1(x)
        attn_out = self.attn(
            q=x_norm,
            k=x_norm,
            v=x_norm,
            mask = mask
        )
        x = x + self.dropout(attn_out)
        x_norm = self.ln2(x)
        x = x + self.ff(x_norm)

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
    def forward(self, item_ids):
        batch_size, seq_len = item_ids.shape

        if seq_len > self.max_seq_len:
            raise ValueError("Sequence length exceeds max_seq_len")

        positions = torch.arange(seq_len, device=item_ids.device)
        positions = positions.unsqueeze(0).expand(batch_size, seq_len)

        x = self.item_emb(item_ids) + self.pos_emb(positions)
        x = self.dropout(x)

        for block in self.layers:
            x = block(x)

        x = self.ln(x)
        logits = self.out_proj(x)

        return logits