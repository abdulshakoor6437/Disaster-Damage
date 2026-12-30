"""Shared Siamese U-Net for xBD building localization and damage assessment.

Architecture:
- Shared pretrained encoder applied to both pre-disaster and post-disaster images.
  Supports 'resnet34', 'resnet50', and 'efficientnet_b0' via timm/smp when available,
  falling back cleanly to torchvision.models.
- Feature fusion at every encoder scale: concat([pre, post, |pre - post|]).
- U-Net decoder with BatchNorm, ReLU, and spatial Dropout2d regularization.
- Two output heads:
  1. 'building': binary building segmentation logits (B, 1, H, W)
  2. 'damage':   5-class damage logits (B, 5, H, W) = background + 4 damage levels
"""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn.functional as F
from torch import nn

try:
    import timm  # type: ignore
    HAS_TIMM = True
except ImportError:
    HAS_TIMM = False

import torchvision.models as tv


class ConvBlock(nn.Module):
    """Double 3x3 Conv-BN-ReLU block with optional spatial Dropout2d."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.2) -> None:
        super().__init__()
        layers: List[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        layers.extend(
            [
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            ]
        )
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _TorchvisionResNetEncoder(nn.Module):
    """Fallback 5-stage feature extractor for torchvision ResNet34/50."""

    def __init__(self, backbone: str, pretrained: bool) -> None:
        super().__init__()
        if backbone == "resnet34":
            weights = tv.ResNet34_Weights.DEFAULT if pretrained else None
            net = tv.resnet34(weights=weights)
            self.channels = [64, 64, 128, 256, 512]
        elif backbone == "resnet50":
            weights = tv.ResNet50_Weights.DEFAULT if pretrained else None
            net = tv.resnet50(weights=weights)
            self.channels = [64, 256, 512, 1024, 2048]
        else:
            raise ValueError(f"Unsupported torchvision ResNet backbone: {backbone}")

        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu)
        self.pool = net.maxpool
        self.l1, self.l2, self.l3, self.l4 = net.layer1, net.layer2, net.layer3, net.layer4

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        c0 = self.stem(x)
        c1 = self.l1(self.pool(c0))
        c2 = self.l2(c1)
        c3 = self.l3(c2)
        c4 = self.l4(c3)
        return [c0, c1, c2, c3, c4]


class _TorchvisionEfficientNetB0Encoder(nn.Module):
    """Fallback 5-stage feature extractor for torchvision EfficientNet-B0."""

    def __init__(self, pretrained: bool) -> None:
        super().__init__()
        weights = tv.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        feats = tv.efficientnet_b0(weights=weights).features
        self.s0 = nn.Sequential(feats[0], feats[1])  # stride 2 -> 16 ch
        self.s1 = feats[2]                            # stride 4 -> 24 ch
        self.s2 = feats[3]                            # stride 8 -> 40 ch
        self.s3 = nn.Sequential(feats[4], feats[5])  # stride 16 -> 112 ch
        self.s4 = nn.Sequential(feats[6], feats[7])  # stride 32 -> 320 ch
        self.channels = [16, 24, 40, 112, 320]

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        c0 = self.s0(x)
        c1 = self.s1(c0)
        c2 = self.s2(c1)
        c3 = self.s3(c2)
        c4 = self.s4(c3)
        return [c0, c1, c2, c3, c4]


def _build_encoder(backbone: str, pretrained: bool) -> Tuple[nn.Module, List[int], str]:
    """Build a 5-stage encoder using timm when available, else torchvision."""
    name = backbone.lower()
    if HAS_TIMM and name in {"resnet34", "resnet50", "efficientnet_b0"}:
        enc = timm.create_model(
            name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2, 3, 4),
        )
        channels = list(enc.feature_info.channels())
        return enc, channels, f"timm:{name}"

    if name in {"resnet34", "resnet50"}:
        enc = _TorchvisionResNetEncoder(name, pretrained=pretrained)
        return enc, enc.channels, f"torchvision:{name}"
    if name == "efficientnet_b0":
        enc = _TorchvisionEfficientNetB0Encoder(pretrained=pretrained)
        return enc, enc.channels, f"torchvision:{name}"
    raise ValueError(f"Unsupported backbone '{backbone}'. Choose from: resnet34, resnet50, efficientnet_b0.")


class SiameseUNet(nn.Module):
    """Siamese U-Net with concat + absolute-difference fusion and dual prediction heads."""

    def __init__(
        self,
        backbone: str = "resnet34",
        pretrained: bool = True,
        dropout: float = 0.2,
        num_damage_classes: int = 5,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone
        self.encoder, ch, self.encoder_source = _build_encoder(backbone, pretrained=pretrained)
        c0, c1, c2, c3, c4 = ch

        # Decoder widths scaled cleanly for both ResNet and EfficientNet backbones
        dec_c4 = min(512, max(256, c4))
        dec_c3 = 256
        dec_c2 = 128
        dec_c1 = 64
        dec_c0 = 48

        # Each scale fuses [pre, post, |pre - post|] -> 3 * c_i channels
        self.center = ConvBlock(c4 * 3, dec_c4, dropout=dropout)
        self.d3 = ConvBlock(dec_c4 + c3 * 3, dec_c3, dropout=dropout)
        self.d2 = ConvBlock(dec_c3 + c2 * 3, dec_c2, dropout=dropout)
        self.d1 = ConvBlock(dec_c2 + c1 * 3, dec_c1, dropout=dropout)
        self.d0 = ConvBlock(dec_c1 + c0 * 3, dec_c0, dropout=dropout * 0.5)

        # Separate task heads for binary building localization and 5-class damage grading
        self.building_head = nn.Sequential(
            nn.Conv2d(dec_c0, dec_c0 // 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(dec_c0 // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(dec_c0 // 2, 1, kernel_size=1),
        )
        self.damage_head = nn.Sequential(
            nn.Conv2d(dec_c0, dec_c0, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(dec_c0),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout * 0.5),
            nn.Conv2d(dec_c0, num_damage_classes, kernel_size=1),
        )

    def encoder_parameters(self) -> List[nn.Parameter]:
        """Parameters belonging to the shared pretrained encoder (lower LR)."""
        return list(self.encoder.parameters())

    def decoder_parameters(self) -> List[nn.Parameter]:
        """Parameters belonging to the decoder and prediction heads (higher LR)."""
        enc_ids = {id(p) for p in self.encoder.parameters()}
        return [p for p in self.parameters() if id(p) not in enc_ids]

    @staticmethod
    def _fuse(feat_pre: torch.Tensor, feat_post: torch.Tensor) -> torch.Tensor:
        return torch.cat([feat_pre, feat_post, torch.abs(feat_pre - feat_post)], dim=1)

    @staticmethod
    def _up(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, pre: torch.Tensor, post: torch.Tensor) -> dict[str, torch.Tensor]:
        p = self.encoder(pre)
        q = self.encoder(post)

        x = self.center(self._fuse(p[4], q[4]))
        x = self.d3(torch.cat([self._up(x, p[3]), self._fuse(p[3], q[3])], dim=1))
        x = self.d2(torch.cat([self._up(x, p[2]), self._fuse(p[2], q[2])], dim=1))
        x = self.d1(torch.cat([self._up(x, p[1]), self._fuse(p[1], q[1])], dim=1))
        x = self.d0(torch.cat([self._up(x, p[0]), self._fuse(p[0], q[0])], dim=1))

        # Upsample from stride 2 back to input resolution
        x = F.interpolate(x, size=pre.shape[-2:], mode="bilinear", align_corners=False)
        return {
            "building": self.building_head(x),
            "damage": self.damage_head(x),
        }
