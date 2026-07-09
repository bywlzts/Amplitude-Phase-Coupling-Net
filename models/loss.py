"""Loss functions for the FourLLIE enhancement framework."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from math import exp


class CharbonnierLoss(nn.Module):
    """Charbonnier loss (smooth L1 variant).

    Args:
        eps: Numerical stability constant.
        reduction: 'sum' or 'mean'.
    """

    def __init__(self, eps: float = 1e-6, reduction: str = 'sum'):
        super().__init__()
        self.eps = eps
        self.reduction = reduction

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        diff = x - y
        loss = torch.sqrt(diff * diff + self.eps)
        if self.reduction == 'sum':
            return torch.sum(loss)
        return torch.mean(loss)


class VGG19(nn.Module):
    """Pretrained VGG19 feature extractor.

    Args:
        requires_grad: Whether to allow gradient computation.
    """

    def __init__(self, requires_grad: bool = False):
        super().__init__()
        vgg_pretrained_features = torchvision.models.vgg19(
            pretrained=True).features
        self.slice1 = nn.Sequential()
        self.slice2 = nn.Sequential()
        self.slice3 = nn.Sequential()
        self.slice4 = nn.Sequential()
        self.slice5 = nn.Sequential()
        for x in range(2):
            self.slice1.add_module(str(x), vgg_pretrained_features[x])
        for x in range(2, 7):
            self.slice2.add_module(str(x), vgg_pretrained_features[x])
        for x in range(7, 12):
            self.slice3.add_module(str(x), vgg_pretrained_features[x])
        for x in range(12, 21):
            self.slice4.add_module(str(x), vgg_pretrained_features[x])
        for x in range(21, 30):
            self.slice5.add_module(str(x), vgg_pretrained_features[x])
        if not requires_grad:
            for param in self.parameters():
                param.requires_grad = False

    def forward(self, X: torch.Tensor) -> list:
        h_relu1 = self.slice1(X)
        h_relu2 = self.slice2(h_relu1)
        h_relu3 = self.slice3(h_relu2)
        h_relu4 = self.slice4(h_relu3)
        h_relu5 = self.slice5(h_relu4)
        return [h_relu1, h_relu2, h_relu3, h_relu4, h_relu5]


class VGGLoss(nn.Module):
    """Perceptual loss using pretrained VGG19 features."""

    def __init__(self):
        super().__init__()
        self.vgg = VGG19().cuda()
        self.criterion = nn.L1Loss(reduction='sum')
        self.weights = [1.0 / 32, 1.0 / 16, 1.0 / 8, 1.0 / 4, 1.0]

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x_vgg, y_vgg = self.vgg(x), self.vgg(y)
        loss = 0.0
        for i in range(len(x_vgg)):
            loss += self.weights[i] * self.criterion(
                x_vgg[i], y_vgg[i].detach())
        return loss


def _gaussian(window_size: int, sigma: float) -> torch.Tensor:
    """Generate a 1D Gaussian kernel."""
    gauss = torch.Tensor([
        exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2))
        for x in range(window_size)])
    return gauss / gauss.sum()


def _create_window(window_size: int, channel: int) -> torch.Tensor:
    """Create a 2D Gaussian window for SSIM computation."""
    _1D_window = _gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    return _2D_window.expand(
        channel, 1, window_size, window_size).contiguous()


class SSIM(nn.Module):
    """Structural Similarity Index loss (1 - SSIM).

    Args:
        window_size: Size of the Gaussian window.
        size_average: If True, average over the batch.
    """

    def __init__(self, window_size: int = 11, size_average: bool = True):
        super().__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.channel = 1
        self.window = _create_window(window_size, self.channel)

    def forward(self, img1: torch.Tensor,
                img2: torch.Tensor) -> torch.Tensor:
        _, channel, _, _ = img1.size()

        if channel == self.channel and self.window.data.type() == img1.data.type():
            window = self.window
        else:
            window = _create_window(self.window_size, channel)
            if img1.is_cuda:
                window = window.cuda(img1.get_device())
            window = window.type_as(img1)
            self.window = window
            self.channel = channel

        return self._ssim(img1, img2, window)

    def _ssim(self, img1: torch.Tensor, img2: torch.Tensor,
              window: torch.Tensor) -> torch.Tensor:
        mu1 = F.conv2d(
            img1, window, padding=self.window_size // 2, groups=self.channel)
        mu2 = F.conv2d(
            img2, window, padding=self.window_size // 2, groups=self.channel)

        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2

        sigma1_sq = F.conv2d(
            img1 * img1, window, padding=self.window_size // 2,
            groups=self.channel) - mu1_sq
        sigma2_sq = F.conv2d(
            img2 * img2, window, padding=self.window_size // 2,
            groups=self.channel) - mu2_sq
        sigma12 = F.conv2d(
            img1 * img2, window, padding=self.window_size // 2,
            groups=self.channel) - mu1_mu2

        C1 = 0.01 ** 2
        C2 = 0.03 ** 2

        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
            (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

        if self.size_average:
            return ssim_map.mean()
        return ssim_map.mean(1).mean(1).mean(1)


class GradientLoss(nn.Module):
    """Sobel-based gradient loss for edge-aware training."""

    def __init__(self):
        super().__init__()
        kernel_x = torch.tensor(
            [[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]
        ).view(1, 1, 3, 3)
        kernel_y = torch.tensor(
            [[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]]
        ).view(1, 1, 3, 3)
        self.register_buffer('weight_x', kernel_x)
        self.register_buffer('weight_y', kernel_y)
        self.l1 = nn.L1Loss()

    def forward(self, pred: torch.Tensor,
                target: torch.Tensor) -> torch.Tensor:
        weight_x = self.weight_x.repeat(3, 1, 1, 1)
        weight_y = self.weight_y.repeat(3, 1, 1, 1)

        pred_grad_x = F.conv2d(pred, weight_x, padding=1, groups=3)
        pred_grad_y = F.conv2d(pred, weight_y, padding=1, groups=3)
        target_grad_x = F.conv2d(target, weight_x, padding=1, groups=3)
        target_grad_y = F.conv2d(target, weight_y, padding=1, groups=3)

        return self.l1(pred_grad_x, target_grad_x) + self.l1(
            pred_grad_y, target_grad_y)
