
import torch
import math
from torch import nn
from pydantic import BaseModel
from torch.nn import functional as F


class ModelConfig(BaseModel):
    context_len: int = 4096
    embd_dim: int = 512
    n_heads: int = 8
    head_dim: int = 64


def precompute_rope_params(head_dim, theta_base=10_000, context_length=4096):
    assert head_dim % 2 == 0, "Embedding dimension must be even"    
    inv_freq = 1.0 / (theta_base ** (torch.arange(0, head_dim, 2)[: (head_dim // 2)].float() / head_dim))
    positions = torch.arange(context_length)
    angles = positions.unsqueeze(1) * inv_freq.unsqueeze(0)
    angles = torch.cat([angles, angles], dim=1)
    cos = torch.cos(angles)
    sin = torch.sin(angles)
    return cos, sin

def compute_rope(x, cos, sin):
    # x: (batch_size, num_heads, seq_len, head_dim)
    batch_size, num_heads, seq_len, head_dim = x.shape
    assert head_dim % 2 == 0, "Head dimension must be even"

    # Split x into first half and second half
    x1 = x[..., : head_dim // 2]  # First half
    x2 = x[..., head_dim // 2 :]  # Second half

    # Adjust sin and cos shapes
    cos = cos[:seq_len, :].unsqueeze(0).unsqueeze(0)  # Shape: (1, 1, seq_len, head_dim)
    sin = sin[:seq_len, :].unsqueeze(0).unsqueeze(0)

    # Apply the rotary transformation
    rotated = torch.cat((-x2, x1), dim=-1)
    x_rotated = (x * cos) + (rotated * sin)

    return x_rotated.to(dtype=x.dtype)




class MultiHeadAttention(nn.Module):
    def __init__(self, model_config: ModelConfig):
        super().__init__()
        self.n_heads = model_config.n_heads
        self.head_dim = model_config.head_dim
        self.embd_dim = model_config.embd_dim

        self.qkv_proj = nn.Linear(self.embd_dim, 3*self.embd_dim)
        self.out_proj = nn.Linear(self.embd_dim, self.embd_dim)

        self.register_buffer("mask", torch.triu(torch.ones(model_config.context_len, model_config.context_len), diagonal=1))

    def forward(self, x, cos_sin):
        B, S, C = x.shape
        q, k, v = self.qkv_proj(x).reshape(B, S, 3, self.n_heads, self.head_dim).unbind(dim=2)

        q = q.transpose(1, 2)  #(B, nh, S, hd)  
        k = k.transpose(1, 2)  #(B, nh, S, hd) 
        v = v.transpose(1, 2)   #(B, nh, S, hd) 

        cos, sin = cos_sin
        q = compute_rope(q, cos, sin)
        k = compute_rope(k, cos, sin)

        attn_product = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        mask_bool = self.mask.bool()[:S, :S]
        attn_product.masked_fill_(mask_bool, -torch.inf)
        attn_product = F.softmax(attn_product, dim=-1) #(B, nh, S, S)
        output = attn_product @ v # (B, nh, S, hd)

        output = output.transpose(1, 2).contiguous().view(B, S, C)
        output = self.out_proj(output)

        return output



if __name__ == "__main__":
    mlha = MultiHeadAttention(ModelConfig())
    cos_sin = precompute_rope_params(head_dim=64, context_length=4096)
    with torch.no_grad():
        res = mlha(torch.randn(10, 123, 512), cos_sin)
    print(res.shape)
