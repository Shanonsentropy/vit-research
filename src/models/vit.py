import torch
from torch import nn

from src.models.patch_embed import PatchEmbed
from src.models.transformer_encoder import TransformerEncoderLayer


class ViT(nn.Module):
    def __init__(
        self,
        input_height: int,
        input_width: int,
        patch_size: int,
        n_input_channels: int,
        embedding_dim: int,
        n_transformer_layers: int,
        n_heads: int,
        mlp_ratio: float,
        dropout_rate: float,
        attention_dropout_rate: float,
        drop_path_rate: float,
        num_classes: int,
        qkv_bias: bool = True,
    ):
        super().__init__()

        self.patch_embed = PatchEmbed(
            input_height=input_height,
            input_width=input_width,
            n_input_channels=n_input_channels,
            patch_size=patch_size,
            embedding_dim=embedding_dim,
        )

        self.n_patches = self.patch_embed.n_patches
        self.n_tokens = self.n_patches + 1  # +1 for cls token
        self.embedding_dim = embedding_dim

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embedding_dim))
        self.positional_embeddings = nn.Parameter(torch.zeros(1, self.n_tokens, embedding_dim))
        self.embedding_dropout = nn.Dropout(dropout_rate)

        drop_path_rates = torch.linspace(0, drop_path_rate, n_transformer_layers).tolist()
        self.blocks = nn.ModuleList([
            TransformerEncoderLayer(
                embedding_dim=embedding_dim,
                n_heads=n_heads,
                mlp_ratio=mlp_ratio,
                dropout_rate=dropout_rate,
                attention_dropout_rate=attention_dropout_rate,
                drop_path_rate=drop_path_rates[i],
                qkv_bias=qkv_bias,
            )
            for i in range(n_transformer_layers)
        ])

        self.norm = nn.LayerNorm(embedding_dim)
        self.head = nn.Linear(embedding_dim, num_classes)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.positional_embeddings, std=0.02)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns encoded cls token representation: (B, D)
        """
        b = x.shape[0]

        x = self.patch_embed(x)  # (B, N, D)

        cls_token = self.cls_token.expand(b, -1, -1)  # (B, 1, D)
        x = torch.cat((cls_token, x), dim=1)          # (B, 1 + N, D)

        x = x + self.positional_embeddings
        x = self.embedding_dropout(x)

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)
        return x[:, 0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.forward_features(x)
        x = self.head(x)
        return x