import torch
from torch import nn


class PatchEmbed(nn.Module):
    """
    Convert an image of shape (B, C, H, W) into a sequence of patch embeddings
    of shape (B, N, D), where:
        N = (H / P) * (W / P)
        D = embedding_dim
    """
    def __init__(
        self,
        input_height: int,
        input_width: int,
        n_input_channels: int,
        patch_size: int,
        embedding_dim: int,
    ):
        super().__init__()

        assert input_height % patch_size == 0, (
            f"input_height={input_height} must be divisible by patch_size={patch_size}"
        )
        assert input_width % patch_size == 0, (
            f"input_width={input_width} must be divisible by patch_size={patch_size}"
        )

        self.input_height = input_height
        self.input_width = input_width
        self.patch_size = patch_size
        self.n_patches_h = input_height // patch_size
        self.n_patches_w = input_width // patch_size
        self.n_patches = self.n_patches_h * self.n_patches_w

        self.proj = nn.Conv2d(
            in_channels=n_input_channels,
            out_channels=embedding_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, C, H, W)
        returns: (B, N, D)
        """
        b, c, h, w = x.shape
        if h != self.input_height or w != self.input_width:
            raise ValueError(
                f"Expected input spatial size ({self.input_height}, {self.input_width}), "
                f"got ({h}, {w})"
            )

        x = self.proj(x)                  # (B, D, H/P, W/P)
        x = x.flatten(2)                 # (B, D, N)
        x = x.transpose(1, 2)            # (B, N, D)
        return x