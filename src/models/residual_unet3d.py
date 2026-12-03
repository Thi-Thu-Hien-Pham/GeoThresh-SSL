from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.base import BaseModel, ModelConfig, ModelOutput


class ConvBlock3D(nn.Module):
    """
    Two 3D convolutions with residual shortcut, InstanceNorm, and LeakyReLU.
    """

    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.InstanceNorm3d(out_channels, affine=True)
        self.act1 = nn.LeakyReLU(negative_slope=0.01, inplace=True)

        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.InstanceNorm3d(out_channels, affine=True)
        self.act2 = nn.LeakyReLU(negative_slope=0.01, inplace=True)

        self.dropout = nn.Dropout3d(dropout) if dropout > 0 else nn.Identity()

        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.InstanceNorm3d(out_channels, affine=True),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.shortcut(x)
        out = self.act1(self.norm1(self.conv1(x)))
        out = self.dropout(out)
        out = self.norm2(self.conv2(out))
        out = self.act2(out + res)
        return out


class SemiResidualUNet3D(BaseModel):
    """
    Standardized 3D Residual U-Net with boundary and multi-scale auxiliary heads.
    Optimized for semi-supervised training under 16GB GPU VRAM constraints.
    """

    def __init__(self, config: Optional[ModelConfig] = None):
        super().__init__(config)
        c = self.config
        in_c = c.in_channels
        num_classes = c.num_seg_classes
        base_c = getattr(c, "base_channels", 24)
        dropout = getattr(c, "dropout", 0.1)

        # Encoder
        self.enc1 = ConvBlock3D(in_c, base_c, dropout=0.0)
        self.down1 = nn.Conv3d(base_c, base_c * 2, kernel_size=2, stride=2)

        self.enc2 = ConvBlock3D(base_c * 2, base_c * 2, dropout=dropout)
        self.down2 = nn.Conv3d(base_c * 2, base_c * 4, kernel_size=2, stride=2)

        self.enc3 = ConvBlock3D(base_c * 4, base_c * 4, dropout=dropout)
        self.down3 = nn.Conv3d(base_c * 4, base_c * 8, kernel_size=2, stride=2)

        # Bottleneck
        self.bottleneck = ConvBlock3D(base_c * 8, base_c * 8, dropout=dropout)

        # Decoder
        self.up3 = nn.ConvTranspose3d(base_c * 8, base_c * 4, kernel_size=2, stride=2)
        self.dec3 = ConvBlock3D(base_c * 8, base_c * 4, dropout=dropout)

        self.up2 = nn.ConvTranspose3d(base_c * 4, base_c * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock3D(base_c * 4, base_c * 2, dropout=dropout)

        self.up1 = nn.ConvTranspose3d(base_c * 2, base_c, kernel_size=2, stride=2)
        self.dec1 = ConvBlock3D(base_c * 2, base_c, dropout=0.0)

        # Primary Segmentation Head
        self.seg_head = nn.Conv3d(base_c, num_classes, kernel_size=1)

        # Boundary Edge Head (for uncertainty and boundary awareness)
        self.edge_head = nn.Conv3d(base_c, 1, kernel_size=1)

        # Auxiliary Deep Supervision Head at resolution 2
        self.aux_head = nn.Conv3d(base_c * 2, num_classes, kernel_size=1)

    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False,
        **kwargs,
    ) -> ModelOutput:
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))

        # Bottleneck
        b = self.bottleneck(self.down3(e3))

        # Decoder
        d3 = self.up3(b)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        # Outputs
        seg_logits = self.seg_head(d1)
        edge_logits = self.edge_head(d1)

        # Aux deep supervision (upsampled to match input spatial size)
        aux_logits = F.interpolate(
            self.aux_head(d2),
            size=seg_logits.shape[2:],
            mode="trilinear",
            align_corners=False,
        )

        return ModelOutput(
            seg_logits=seg_logits,
            edge_logits=edge_logits,
            aux_seg_logits=aux_logits,
            latent_feat=b if return_features else None,
        )
