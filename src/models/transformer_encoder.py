import torch
from torch import nn


def drop_path(x: torch.Tensor, drop_prob: float = 0.0, training: bool = False) -> torch.Tensor:
    """
    Stochastic depth per sample.
    Drops entire residual branch with probability drop_prob.
    """
    if drop_prob == 0.0 or not training:
        return x

    keep_prob = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # broadcast across all non-batch dims
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    return x * random_tensor / keep_prob


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return drop_path(x, self.drop_prob, self.training)


class MultiHeadSelfAttention(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        n_heads: int,
        attn_dropout_rate: float = 0.0,
        proj_dropout_rate: float = 0.0,
        qkv_bias: bool = True,
    ):
        super().__init__()

        if embedding_dim % n_heads != 0:
            raise ValueError(
                f"embedding_dim={embedding_dim} must be divisible by n_heads={n_heads}"
            )

        self.embedding_dim = embedding_dim
        self.n_heads = n_heads
        self.head_dim = embedding_dim // n_heads
        self.scale = self.head_dim ** -0.5

        self.qkv_proj = nn.Linear(embedding_dim, 3 * embedding_dim, bias=qkv_bias)
        self.attn_dropout = nn.Dropout(attn_dropout_rate)
        self.out_proj = nn.Linear(embedding_dim, embedding_dim)
        self.proj_dropout = nn.Dropout(proj_dropout_rate)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.qkv_proj.weight)
        if self.qkv_proj.bias is not None:
            nn.init.zeros_(self.qkv_proj.bias)

        nn.init.xavier_uniform_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, N, D)
        returns: (B, N, D)
        """
        b, n, d = x.shape

        qkv = self.qkv_proj(x)                         # (B, N, 3D)
        qkv = qkv.reshape(b, n, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)              # (3, B, H, N, Hd)
        q, k, v = qkv.unbind(dim=0)                   # each: (B, H, N, Hd)

        attn_scores = (q @ k.transpose(-2, -1)) * self.scale   # (B, H, N, N)
        attn_weights = attn_scores.softmax(dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        out = attn_weights @ v                        # (B, H, N, Hd)
        out = out.transpose(1, 2).reshape(b, n, d)   # (B, N, D)
        out = self.out_proj(out)
        out = self.proj_dropout(out)
        return out


class MLP(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        mlp_ratio: float = 4.0,
        dropout_rate: float = 0.0,
    ):
        super().__init__()

        hidden_dim = int(embedding_dim * mlp_ratio)

        self.fc1 = nn.Linear(embedding_dim, hidden_dim)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(hidden_dim, embedding_dim)
        self.drop2 = nn.Dropout(dropout_rate)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x


class TransformerEncoderLayer(nn.Module):
    """
    Pre-norm Transformer encoder block, as in ViT.
    """
    def __init__(
        self,
        embedding_dim: int,
        n_heads: int,
        mlp_ratio: float = 4.0,
        dropout_rate: float = 0.0,
        attention_dropout_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        qkv_bias: bool = True,
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(embedding_dim)
        self.attn = MultiHeadSelfAttention(
            embedding_dim=embedding_dim,
            n_heads=n_heads,
            attn_dropout_rate=attention_dropout_rate,
            proj_dropout_rate=dropout_rate,
            qkv_bias=qkv_bias,
        )
        self.drop_path1 = DropPath(drop_path_rate) if drop_path_rate > 0.0 else nn.Identity()

        self.norm2 = nn.LayerNorm(embedding_dim)
        self.mlp = MLP(
            embedding_dim=embedding_dim,
            mlp_ratio=mlp_ratio,
            dropout_rate=dropout_rate,
        )
        self.drop_path2 = DropPath(drop_path_rate) if drop_path_rate > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path1(self.attn(self.norm1(x)))
        x = x + self.drop_path2(self.mlp(self.norm2(x)))
        return x