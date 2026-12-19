"""1-channel Grayscale ResNet18 + Bidirectional GRU + Temporal Attention model."""

from typing import Dict, Iterable, List, Tuple

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class TemporalAttentionPool(nn.Module):
    """Additive temporal attention pooling over [B, T, D] sequence hidden states."""

    def __init__(self, input_dim: int = 256, attn_dim: int = 128) -> None:
        super().__init__()
        self.proj = nn.Linear(input_dim, attn_dim)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # h: [B, T, D]
        scores = self.v(torch.tanh(self.proj(h))).squeeze(-1)  # [B, T]
        attn_weights = torch.softmax(scores, dim=1)  # [B, T]
        context = torch.bmm(attn_weights.unsqueeze(1), h).squeeze(1)  # [B, D]
        return context, attn_weights


class GrayResNet18_BiGRU_Attn(nn.Module):
    """
    1-channel grayscale spatial-temporal video classifier.
    Uses channel-summed ResNet18 conv1 weights, frozen-BN eval protection,
    a 2-layer BiGRU, and Temporal Attention pooling.
    """

    def __init__(
        self,
        pretrained: bool = True,
        gru_hidden: int = 128,
        gru_layers: int = 2,
        spatial_dropout: float = 0.4,
        gru_dropout: float = 0.3,
        head_dropout: float = 0.4,
    ) -> None:
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet18(weights=weights)

        # Convert 3-channel conv1 to 1-channel grayscale via exact channel sum
        old_conv1 = backbone.conv1
        new_conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=old_conv1.out_channels,
            kernel_size=old_conv1.kernel_size,
            stride=old_conv1.stride,
            padding=old_conv1.padding,
            bias=False,
        )
        with torch.no_grad():
            new_conv1.weight.copy_(old_conv1.weight.sum(dim=1, keepdim=True))
        backbone.conv1 = new_conv1
        backbone.fc = nn.Identity()

        self.backbone = backbone
        self.spatial_dropout = nn.Dropout(spatial_dropout)
        self.gru = nn.GRU(
            input_size=512,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=gru_dropout if gru_layers > 1 else 0.0,
        )
        temporal_dim = gru_hidden * 2
        self.attention = TemporalAttentionPool(input_dim=temporal_dim, attn_dim=128)
        self.classifier = nn.Sequential(
            nn.LayerNorm(temporal_dim),
            nn.Dropout(head_dropout),
            nn.Linear(temporal_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def _enforce_frozen_bn_eval(self) -> None:
        """Keep all frozen BatchNorm2d layers in .eval() so running mean/var do not drift."""
        for module in self.backbone.modules():
            if isinstance(module, nn.BatchNorm2d):
                if not any(p.requires_grad for p in module.parameters()):
                    module.eval()

    def train(self, mode: bool = True):
        """Override train() to guarantee frozen backbone BatchNorm2d stays in eval mode."""
        super().train(mode)
        if mode:
            self._enforce_frozen_bn_eval()
        return self

    def set_training_stage(
        self,
        stage: int,
        unfreeze_stages: Iterable[str] = ("layer3", "layer4"),
    ) -> None:
        """
        Configure Stage 1 (entire ResNet18 frozen) or Stage 2 (unfreeze selected ResNet stages).
        """
        for param in self.backbone.parameters():
            param.requires_grad = False

        if stage == 1:
            pass
        elif stage == 2:
            valid_blocks = {"conv1", "bn1", "layer1", "layer2", "layer3", "layer4"}
            for name in unfreeze_stages:
                if name not in valid_blocks:
                    raise ValueError(f"Unknown ResNet18 block '{name}'")
                block = getattr(self.backbone, name)
                for param in block.parameters():
                    param.requires_grad = True
        else:
            raise ValueError(f"Stage must be 1 or 2, got {stage}")

        for head_mod in (self.gru, self.attention, self.classifier):
            for param in head_mod.parameters():
                param.requires_grad = True

        self._enforce_frozen_bn_eval()

    def encode_frames(self, x_4d: torch.Tensor) -> torch.Tensor:
        """Encode [N, 1, H, W] grayscale frames into [N, 512] spatial embeddings."""
        feats = self.backbone(x_4d)
        return self.spatial_dropout(feats)

    def forward_from_embeddings(self, emb_3d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Classify [B, T, 512] spatial embeddings -> (logits [B, 1], attn_weights [B, T])."""
        gru_out, _ = self.gru(emb_3d)
        context, attn_weights = self.attention(gru_out)
        logits = self.classifier(context)
        return logits, attn_weights

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass for [B, T, 1, H, W] video clips -> (logits [B, 1], attn_weights [B, T])."""
        b, t, c, h, w = x.shape
        x_4d = x.reshape(b * t, c, h, w)
        emb = self.encode_frames(x_4d).reshape(b, t, -1)
        return self.forward_from_embeddings(emb)


def count_parameters(model: GrayResNet18_BiGRU_Attn) -> Dict[str, int]:
    """Summarize total, trainable, frozen, and BatchNorm2d train/eval layer counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    bn_total = 0
    bn_eval = 0
    for m in model.backbone.modules():
        if isinstance(m, nn.BatchNorm2d):
            bn_total += 1
            if not m.training:
                bn_eval += 1
    return {
        "total_params": total,
        "trainable_params": trainable,
        "frozen_params": frozen,
        "bn_total": bn_total,
        "bn_in_eval": bn_eval,
    }


def build_optimizer(
    model: GrayResNet18_BiGRU_Attn,
    head_lr: float = 5e-4,
    backbone_lr: float = 2.5e-5,
    weight_decay: float = 1e-2,
) -> torch.optim.AdamW:
    """Build AdamW with differential learning rates for unfrozen backbone vs temporal head."""
    backbone_decay: List[torch.nn.Parameter] = []
    backbone_no_decay: List[torch.nn.Parameter] = []
    head_decay: List[torch.nn.Parameter] = []
    head_no_decay: List[torch.nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_no_decay = param.ndim <= 1 or name.endswith(".bias")
        is_backbone = name.startswith("backbone.")
        if is_backbone:
            (backbone_no_decay if is_no_decay else backbone_decay).append(param)
        else:
            (head_no_decay if is_no_decay else head_decay).append(param)

    param_groups = []
    if backbone_decay:
        param_groups.append({"params": backbone_decay, "lr": backbone_lr, "weight_decay": weight_decay, "name": "backbone_decay"})
    if backbone_no_decay:
        param_groups.append({"params": backbone_no_decay, "lr": backbone_lr, "weight_decay": 0.0, "name": "backbone_no_decay"})
    if head_decay:
        param_groups.append({"params": head_decay, "lr": head_lr, "weight_decay": weight_decay, "name": "head_decay"})
    if head_no_decay:
        param_groups.append({"params": head_no_decay, "lr": head_lr, "weight_decay": 0.0, "name": "head_no_decay"})

    return torch.optim.AdamW(param_groups)
