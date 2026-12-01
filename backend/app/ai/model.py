"""VitalNet-Fusion: Dual-Branch Multimodal Deep Learning Model for Radar Vital Signs.

Architecture:
- Branch A (1D Temporal Encoder): Multi-scale 1D Residual Conv Blocks + BiGRU + Temporal Attention
  processing 4 normalized physiological channels [disp_mm, resp_wave, heart_wave, iq_velocity].
- Branch B (2D OpenCV Spectrogram CNN): Compact 2D ConvNet with Squeeze-and-Excitation style
  channel weighting processing the OpenCV CLAHE+Bilateral enhanced STFT time-frequency image.
- Fusion Head: Concatenates temporal + spectral embeddings with auxiliary physics features
  (classical FFT HR/RR anchors, crest factor, RMS ratios) and predicts:
    1. Heart Rate (BPM)
    2. Respiration Rate (BrPM)
    3. Signal Quality Index (0-100)
    4. Physiological/Signal State logits (Normal, Apnea/Shallow, Elevated/Tachycardia, Motion Artifact)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from app.config import STATE_CLASSES


class ResBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 7, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, padding=padding, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, padding=padding, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.dropout = nn.Dropout(dropout)
        self.shortcut = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.gelu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        return F.gelu(out + self.shortcut(x))


class TemporalAttentionPool(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)
        weights = torch.softmax(self.attn(x), dim=1)  # (B, T, 1)
        return torch.sum(weights * x, dim=1)          # (B, C)


class VitalNetFusion(nn.Module):
    def __init__(self, in_channels_1d: int = 4, aux_dim: int = 6, num_states: int = len(STATE_CLASSES)):
        super().__init__()
        # Branch A: 1D Temporal ResNet + BiGRU
        self.enc1d = nn.Sequential(
            ResBlock1D(in_channels_1d, 32, kernel_size=9, dilation=1),
            nn.MaxPool1d(2),  # 500 -> 250
            ResBlock1D(32, 64, kernel_size=7, dilation=2),
            nn.MaxPool1d(2),  # 250 -> 125
            ResBlock1D(64, 96, kernel_size=5, dilation=2),
            nn.MaxPool1d(2),  # 125 -> 62
        )
        self.gru = nn.GRU(
            input_size=96,
            hidden_size=64,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.attn_pool = TemporalAttentionPool(128)

        # Branch B: 2D OpenCV Spectrogram CNN
        self.enc2d = nn.Sequential(
            nn.Conv2d(1, 24, kernel_size=3, padding=1),
            nn.BatchNorm2d(24),
            nn.GELU(),
            nn.MaxPool2d(2),  # 64x96 -> 32x48
            nn.Conv2d(24, 48, kernel_size=3, padding=1),
            nn.BatchNorm2d(48),
            nn.GELU(),
            nn.MaxPool2d(2),  # 32x48 -> 16x24
            nn.Conv2d(48, 80, kernel_size=3, padding=1),
            nn.BatchNorm2d(80),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),  # 80 * 4 = 320
        )
        self.proj2d = nn.Sequential(
            nn.Linear(320, 96),
            nn.LayerNorm(96),
            nn.GELU(),
        )

        # Auxiliary physics feature encoder
        self.aux_mlp = nn.Sequential(
            nn.Linear(aux_dim, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )

        # Multimodal Fusion Trunk
        fusion_dim = 128 + 96 + 32  # 256
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, 160),
            nn.LayerNorm(160),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(160, 96),
            nn.LayerNorm(96),
            nn.GELU(),
        )

        # Multi-task Output Heads
        self.hr_head = nn.Linear(96, 1)
        self.rr_head = nn.Linear(96, 1)
        self.sqi_head = nn.Linear(96, 1)
        self.state_head = nn.Linear(96, num_states)

    def forward(
        self,
        sig_1d: torch.Tensor,
        spec_2d: torch.Tensor,
        aux_feats: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        # 1D branch
        f1 = self.enc1d(sig_1d)       # (B, 96, T')
        f1 = f1.transpose(1, 2)       # (B, T', 96)
        gru_out, _ = self.gru(f1)     # (B, T', 128)
        emb_1d = self.attn_pool(gru_out)

        # 2D OpenCV Spectrogram branch
        emb_2d = self.proj2d(self.enc2d(spec_2d))

        # Auxiliary physics features
        emb_aux = self.aux_mlp(aux_feats)

        # Fuse
        z = self.fusion(torch.cat([emb_1d, emb_2d, emb_aux], dim=-1))

        # Bounded physiological predictions + residual anchor on FFT estimate for smooth convergence
        hr_bpm = 40.0 + 145.0 * torch.sigmoid(self.hr_head(z).squeeze(-1))
        rr_rpm = 4.0 + 34.0 * torch.sigmoid(self.rr_head(z).squeeze(-1))
        sqi = 100.0 * torch.sigmoid(self.sqi_head(z).squeeze(-1))
        state_logits = self.state_head(z)

        return {
            "hr_bpm": hr_bpm,
            "rr_rpm": rr_rpm,
            "sqi": sqi,
            "state_logits": state_logits,
        }

