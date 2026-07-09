"""Fourier-domain processing with amplitude-phase interaction.

Implements Phase 1 building blocks: EnhancedFourierTransBlock with
bidirectional amplitude-phase interaction for joint frequency refinement.
"""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class OneStageBlock(nn.Module):
    """Phase 1 amplitude enhancement network.

    A U-Net-like stack of EnhancedFourierTransBlock layers with skip
    connections, operating in the Fourier domain to amplify amplitude
    while preserving phase structure.

    Args:
        nf: Base number of feature channels.
    """

    def __init__(self, nf: int) -> None:
        super(OneStageBlock, self).__init__()
        self.conv0 = nn.Sequential(
            nn.Conv2d(3, nf, 1, 1, 0),
            EnhancedFourierTransBlock(nf),
        )
        self.conv1 = EnhancedFourierTransBlock(nf)
        self.conv2 = EnhancedFourierTransBlock(nf)
        self.conv3 = EnhancedFourierTransBlock(nf)
        self.conv4 = nn.Sequential(
            EnhancedFourierTransBlock(nf * 2),
            nn.Conv2d(nf * 2, nf, 1, 1, 0),
        )
        self.conv5 = nn.Sequential(
            EnhancedFourierTransBlock(nf * 2),
            nn.Conv2d(nf * 2, nf, 1, 1, 0),
        )
        self.convout = nn.Sequential(
            EnhancedFourierTransBlock(nf * 2),
            nn.Conv2d(nf * 2, 3, 1, 1, 0),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with dense skip connections.

        Args:
            x: Input tensor of shape (B, 3, H, W).

        Returns:
            Amplitude-enhanced output of shape (B, 3, H, W).
        """
        x = self.conv0(x)
        x1 = self.conv1(x)
        x2 = self.conv2(x1)
        x3 = self.conv3(x2)
        x4 = self.conv4(torch.cat((x2, x3), dim=1))
        x5 = self.conv5(torch.cat((x1, x4), dim=1))
        xout = self.convout(torch.cat((x, x5), dim=1))
        return xout


class EnhancedFourierTransBlock(nn.Module):
    """Fourier-domain block with amplitude-phase interaction.

    Transforms input to Fourier domain, enhances amplitude via a residual
    network, and jointly refines amplitude and phase through bidirectional
    interaction. The processed spectrum is transformed back to spatial.

    Args:
        nc: Number of channels.
    """

    def __init__(self, nc: int) -> None:
        super(EnhancedFourierTransBlock, self).__init__()
        self.nc = nc

        self.ampprocess = nn.Sequential(
            nn.Conv2d(nc, nc, 1, 1, 0),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(nc, nc, 1, 1, 0),
            nn.ReLU(inplace=True),
        )

        self.interact = AmplitudePhaseInteraction(nc)
        self.fusion = nn.Conv2d(nc * 2, nc, 1, 1, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with FFT-based amplitude enhancement.

        Args:
            x: Input tensor of shape (B, C, H, W).

        Returns:
            Enhanced tensor of shape (B, C, H, W).
        """
        _, _, H, W = x.shape

        x_fourier = torch.fft.rfft2(x, norm="backward")
        amp = torch.abs(x_fourier)
        pha = torch.angle(x_fourier)

        amp_residual = self.ampprocess(amp)
        amp_new = amp + amp_residual

        amp_final, pha_sin_cos_final = self.interact(amp_new, pha)

        cos_phi = pha_sin_cos_final[:, :self.nc, :, :]
        sin_phi = pha_sin_cos_final[:, self.nc:, :, :]

        # Normalize to maintain sin^2 + cos^2 = 1.
        norm_factor = torch.sqrt(cos_phi ** 2 + sin_phi ** 2 + 1e-8)
        cos_phi = cos_phi / norm_factor
        sin_phi = sin_phi / norm_factor

        real = amp_final * cos_phi
        imag = amp_final * sin_phi
        x_complex = torch.complex(real, imag)
        x_reconstructed = torch.fft.irfft2(
            x_complex, s=(H, W), norm="backward")

        return x + x_reconstructed


class AmplitudePhaseInteraction(nn.Module):
    """Bidirectional amplitude-phase interaction module.

    - Phase-to-amplitude: uses phase structure (sin/cos) to modulate
      amplitude scaling.
    - Amplitude-to-phase: uses log-amplitude to generate gating weights
      that fine-tune phase features.

    Args:
        nc: Number of frequency-domain channels.
    """

    def __init__(self, nc: int) -> None:
        super(AmplitudePhaseInteraction, self).__init__()

        self.amp_to_pha = nn.Sequential(
            nn.Conv2d(nc, nc, 1, 1, 0),
            nn.Sigmoid(),
        )

        self.pha_to_amp = nn.Sequential(
            nn.Conv2d(nc * 2, nc, 1, 1, 0),
            nn.LeakyReLU(0.1),
            nn.Conv2d(nc, nc, 1, 1, 0),
            nn.Sigmoid(),
        )

    def forward(self, amp: torch.Tensor,
                pha: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply bidirectional amplitude-phase interaction.

        Args:
            amp: Amplitude spectrum of shape (B, C, H, W').
            pha: Phase spectrum of shape (B, C, H, W').

        Returns:
            Tuple of (amp_final, pha_out) jointly refined.
        """
        pha_sin = torch.sin(pha)
        pha_cos = torch.cos(pha)
        pha_cat = torch.cat([pha_cos, pha_sin], dim=1)

        amp_gate = self.pha_to_amp(pha_cat)
        amp_final = amp * (1 + amp_gate)

        pha_gate = self.amp_to_pha(torch.log(amp + 1e-8))
        pha_cat_refined = pha_cat * pha_gate.repeat(1, 2, 1, 1)
        pha_out = pha_cat + pha_cat_refined

        return amp_final, pha_out
