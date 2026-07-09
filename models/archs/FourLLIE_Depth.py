"""FourLLIE two-phase architecture for low-light image enhancement.

Phase 1: Amplitude enhancement in the Fourier domain.
Phase 2: Spatial-frequency refinement with IR and gradient priors via
cross-attention guided encoder-decoder.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.archs.FourierCom import OneStageBlock
from models.archs.ModelCon import TwoStageBlock


class FourLLIE(nn.Module):
    """FourLLIE two-phase low-light image enhancement model.

    Phase 1 performs global amplitude enhancement in the Fourier domain.
    Phase 2 refines the result using spatial-frequency blocks guided by
    IR (depth) and gradient priors through cross-attention mechanisms.

    Args:
        nf: Number of feature channels for the Phase 2 network.
    """

    def __init__(self, nf: int = 64) -> None:
        super(FourLLIE, self).__init__()
        self.onenet: nn.Module = OneStageBlock(8)
        self.twonet: nn.Module = TwoStageBlock(nf)
        self._phase1_output: Optional[torch.Tensor] = None

    def phase1(self, x: torch.Tensor) -> torch.Tensor:
        """Phase 1: Amplitude enhancement in the Fourier domain.

        Args:
            x: Input low-light image of shape (B, 3, H, W).

        Returns:
            Amplitude-enhanced output of shape (B, 3, H, W).
        """
        _, _, H, W = x.shape
        img_phase1 = self.onenet(x)
        self._phase1_output = img_phase1
        return img_phase1[:, :, :H, :W]

    def phase2(self, x: torch.Tensor, depth: torch.Tensor,
               gradient: torch.Tensor) -> torch.Tensor:
        """Phase 2: Spatial-frequency refinement with IR/gradient priors.

        Concatenates the Phase 1 output with the original input and
        refines through a cross-attention guided encoder-decoder.

        Args:
            x: Original low-light input of shape (B, 3, H, W).
            depth: Infrared/depth prior of shape (B, 3, H, W).
            gradient: Gradient prior of shape (B, 3, H, W).

        Returns:
            Refined output of shape (B, 3, H, W).
        """
        _, _, H, W = x.shape
        out_phase1 = self._phase1_output

        rate = 2 ** 3
        pad_h = (rate - H % rate) % rate
        pad_w = (rate - W % rate) % rate
        if pad_h != 0 or pad_w != 0:
            out_phase1 = F.pad(
                out_phase1, (0, pad_w, 0, pad_h), "reflect")
            x = F.pad(x, (0, pad_w, 0, pad_h), "reflect")

        x_fusion = torch.cat((out_phase1, x), dim=1)
        output = self.twonet(x_fusion, depth, gradient)
        output = output + x
        return output[:, :, :H, :W]

    def forward(self, x: torch.Tensor,
                depth: Optional[torch.Tensor] = None,
                gradient: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Forward pass dispatching to Phase 1 or Phase 1+2.

        Args:
            x: Input low-light image of shape (B, 3, H, W).
            depth: Optional IR/depth prior of shape (B, 3, H, W).
            gradient: Optional gradient prior of shape (B, 3, H, W).

        Returns:
            Enhanced output tensor of shape (B, 3, H, W).
        """
        if depth is None or gradient is None:
            return self.phase1(x)
        return self.phase2(x, depth, gradient)
