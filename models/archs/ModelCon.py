"""Cross-attention guided spatial-frequency refinement (Phase 2).

Implements TwoStageBlock with cross-attention fusion of image features,
IR/depth priors, and gradient priors at multiple resolution levels.
"""

import math

import torch
import torch.nn as nn

from models.archs.iclr.DIEM import DIEMBlock
from models.archs.wtconv import WTConv2d


class TwoStageBlock(nn.Module):
    """Phase 2 encoder-decoder with cross-attention prior fusion.

    An encoder-decoder that fuses Phase 1 output with the original input
    using depth and gradient priors through cross-attention at multiple
    scales. Uses PixelShuffle for upsampling with skip connections.

    Args:
        nf: Number of feature channels.
        num_blocks: (unused, kept for API compatibility).
    """

    def __init__(self, nf: int, num_blocks: int = 2) -> None:
        super(TwoStageBlock, self).__init__()
        # Downsampling for the main image stream.
        self.conv_down_1 = nn.Conv2d(3 * 2, nf, 3, 1, 1, bias=True)
        self.conv_down_2 = nn.Conv2d(nf, nf, 3, 2, 1, bias=True)
        self.conv_down_3 = nn.Conv2d(nf, nf, 3, 2, 1, bias=True)

        # Depth and gradient prior projections.
        self.conv_depth = nn.Conv2d(3, nf, 3, 1, 1, bias=True)
        self.conv_grad = nn.Conv2d(3, nf, 3, 1, 1, bias=True)
        self.conv_depth_down_2 = nn.Conv2d(nf, nf, 3, 2, 1, bias=True)
        self.conv_gradient_down_2 = nn.Conv2d(nf, nf, 3, 2, 1, bias=True)
        self.conv_depth_down_3 = nn.Conv2d(nf, nf, 3, 2, 1, bias=True)
        self.conv_gradient_down_3 = nn.Conv2d(nf, nf, 3, 2, 1, bias=True)

        self.lrelu = nn.LeakyReLU(0.1, inplace=True)

        # Upsampling.
        self.upconv1 = nn.Conv2d(nf * 2, nf * 4, 3, 1, 1, bias=True)
        self.upconv2 = nn.Conv2d(nf * 2, nf * 4, 3, 1, 1, bias=True)
        self.pixel_shuffle = nn.PixelShuffle(2)
        self.HRconv = nn.Conv2d(nf * 2, nf, 3, 1, 1, bias=True)
        self.conv_last = nn.Conv2d(nf, 3, 3, 1, 1, bias=True)

        # Reconstruction head.
        self.recon_head = nn.Sequential(
            FusionResBlock_CA(dim=nf),
            LocalContextBlock(nc=nf, reduction=8),
            FusionResBlock_CA(dim=nf),
        )

        # Cross-attention at multiple scales.
        self.cross_attn_1 = nn.ModuleList([
            cross_attention(nf, num_heads=8) for _ in range(2)])
        self.cross_attn_2 = nn.ModuleList([
            cross_attention(nf, num_heads=8) for _ in range(4)])
        self.cross_attn_3 = nn.ModuleList([
            de_cross_attention(nf) for _ in range(4)])
        self.cross_attn_4 = nn.ModuleList([
            de_cross_attention(nf) for _ in range(2)])

    def forward(self, x: torch.Tensor, depth: torch.Tensor,
                gradient: torch.Tensor) -> torch.Tensor:
        """Forward pass with cross-attention guided refinement.

        Args:
            x: Concatenated Phase 1 output + original, shape (B, 6, H, W).
            depth: IR/depth prior of shape (B, 3, H, W).
            gradient: Gradient prior of shape (B, 3, H, W).

        Returns:
            Refined output of shape (B, 3, H, W).
        """
        fea_1 = self.lrelu(self.conv_down_1(x))
        fea_2 = self.lrelu(self.conv_down_2(fea_1))

        depth_fusion = self.conv_depth(depth)
        gradient_proj = self.conv_grad(gradient)

        gradient_upsampled = self.lrelu(
            self.conv_gradient_down_2(gradient_proj))
        depth_fusion_upsampled = self.lrelu(
            self.conv_depth_down_2(depth_fusion))

        for layer in self.cross_attn_1:
            fea_2, depth_fusion_upsampled = layer(
                fea_2, gradient_upsampled, depth_fusion_upsampled)

        fea_3 = self.lrelu(self.conv_down_3(fea_2))
        fea_3_cross = fea_3

        gradient_upsampled = self.lrelu(
            self.conv_gradient_down_3(gradient_upsampled))
        depth_fusion_upsampled = self.lrelu(
            self.conv_depth_down_3(depth_fusion_upsampled))

        for layer in self.cross_attn_2:
            fea_3, depth_fusion_upsampled = layer(
                fea_3, gradient_upsampled, depth_fusion_upsampled)

        out = torch.cat([fea_3_cross, fea_3], dim=1)
        out = self.lrelu(self.pixel_shuffle(self.upconv1(out)))

        for layer in self.cross_attn_3:
            out = layer(out)

        out = torch.cat([out, fea_2], dim=1)
        out = self.lrelu(self.pixel_shuffle(self.upconv2(out)))

        for layer in self.cross_attn_4:
            out = layer(out)

        out = torch.cat([out, fea_1], dim=1)
        out = self.lrelu(self.HRconv(out))
        out = self.recon_head(out)
        out = self.conv_last(out)

        return out


class FusionResBlock_CA(nn.Module):
    """Residual block with squeeze-and-excitation channel attention.

    Args:
        dim: Number of feature channels.
        reduction: SE bottleneck reduction ratio.
    """

    def __init__(self, dim: int, reduction: int = 8) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(dim, dim, 3, 1, 1)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(dim, dim, 3, 1, 1)

        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // reduction, dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.conv2(self.act(self.conv1(x)))
        res = res * self.se(res)
        return x + res


class MultiConvBlock(nn.Module):
    """Multi-scale grouped convolution block.

    Applies parallel depthwise convolutions with different kernel sizes
    and fuses their outputs with a residual connection.

    Args:
        dim: Number of channels.
        num_heads: Number of parallel branches.
        expand_ratio: (unused).
    """

    def __init__(self, dim: int, num_heads: int = 4,
                 expand_ratio: int = 2) -> None:
        super(MultiConvBlock, self).__init__()
        self.dim = dim
        self.num_heads = num_heads

        self.conv_reduction = nn.Conv2d(
            dim, dim // 4, kernel_size=1, stride=1, bias=True)
        self.leakyrelu = nn.LeakyReLU(0.1, inplace=True)

        self.local_convs = nn.ModuleList([
            nn.Conv2d(dim // 4, dim // 4,
                      kernel_size=(3 + i * 2), padding=(1 + i),
                      stride=1, groups=dim // 4)
            for i in range(num_heads)])

        self.conv_fusion = nn.Conv2d(dim, dim, kernel_size=1, stride=1,
                                     bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_reduced = self.leakyrelu(self.conv_reduction(x))
        multi_scale_features = []
        for conv in self.local_convs:
            x_scale = self.leakyrelu(conv(x_reduced))
            x_scale = x_scale * torch.sigmoid(x_reduced)
            multi_scale_features.append(x_scale)
        x_concat = torch.cat(multi_scale_features, dim=1)
        x_fused = self.conv_fusion(x_concat)
        return x + x_fused


class GuidedFusionRefine_CA(nn.Module):
    """Sequential stack of channel-attention residual blocks.

    Args:
        dim: Number of feature channels.
        num_blocks: Number of FusionResBlock_CA blocks.
    """

    def __init__(self, dim: int, num_blocks: int = 3) -> None:
        super().__init__()
        self.blocks = nn.Sequential(*[
            FusionResBlock_CA(dim) for _ in range(num_blocks)])

    def forward(self, fusion: torch.Tensor) -> torch.Tensor:
        return self.blocks(fusion)


class LocalContextBlock(nn.Module):
    """Enhanced local context block with multi-branch extraction.

    Combines standard 3x3, dilated 3x3, and depthwise 3x3 convolutions
    with SE channel attention and a residual connection.

    Args:
        nc: Number of channels.
        reduction: SE reduction ratio.
    """

    def __init__(self, nc: int, reduction: int = 4) -> None:
        super(LocalContextBlock, self).__init__()
        self.lrelu = nn.LeakyReLU(0.1, inplace=True)

        self.conv3x3 = nn.Conv2d(nc, nc, kernel_size=3, stride=1,
                                 padding=1)
        self.conv3x3_dilated = nn.Conv2d(
            nc, nc, kernel_size=3, stride=1, padding=2, dilation=2)
        self.dwconv = nn.Conv2d(
            nc, nc, kernel_size=3, stride=1, padding=1, groups=nc)

        self.fuse = nn.Conv2d(nc * 4, nc, kernel_size=1, stride=1,
                              padding=0)
        self.se = SEBlock(nc, reduction=reduction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.lrelu(self.conv3x3(x))
        x2 = self.lrelu(self.conv3x3_dilated(x1))
        x3 = self.lrelu(self.dwconv(x2))
        out = torch.cat([x, x1, x2, x3], dim=1)
        out = self.fuse(out)
        out = self.se(out)
        return out + x


class SEBlock(nn.Module):
    """Squeeze-and-excitation channel attention.

    Args:
        channels: Number of channels.
        reduction: Bottleneck reduction ratio.
    """

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super(SEBlock, self).__init__()
        hidden = max(channels // reduction, 4)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, hidden, kernel_size=1, bias=True)
        self.act = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1, bias=True)
        self.gate = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.avg_pool(x)
        w = self.fc1(w)
        w = self.act(w)
        w = self.fc2(w)
        w = self.gate(w)
        return x * w


class cross_attention(nn.Module):
    """Cross-attention with IR/gradient fusion.

    Uses DIEM to fuse IR and gradient priors, then performs cross-
    attention where the fused prior acts as query and image features
    provide keys and values.

    Args:
        in_channels: Number of feature channels.
        num_heads: Number of attention heads.
    """

    def __init__(self, in_channels: int, num_heads: int) -> None:
        super(cross_attention, self).__init__()
        if in_channels % num_heads != 0:
            raise ValueError(
                f"Hidden size ({in_channels}) must be a multiple of "
                f"num_heads ({num_heads})")
        self.num_heads = num_heads
        self.attention_head_size = int(in_channels / num_heads)
        self.inchannels = in_channels

        self.diem = DIEMBlock(
            dim=in_channels, num_heads=4, reduction=8, bias=True)
        self.conv_kv_feature = nn.Conv2d(
            in_channels, in_channels * 2, kernel_size=1)
        self.conv_q_ir_fusion = nn.Conv2d(
            in_channels, in_channels, kernel_size=1)

        self.ir_fusion_Enhancement = GuidedFusionRefine_CA(
            dim=in_channels, num_blocks=2)

        self.conv_gate = nn.Conv2d(
            in_channels * 2, in_channels, kernel_size=1)
        self.outconv = nn.Conv2d(
            in_channels * 2, in_channels, 3, 1, 1, bias=True)
        self.resdiual_block = LocalContextBlock(nc=in_channels)

    def _transpose_for_scores(self, x: torch.Tensor) -> torch.Tensor:
        return x.permute(0, 2, 1, 3)

    def forward(self, feature: torch.Tensor, gradient: torch.Tensor,
                ir_fusion: torch.Tensor):
        ir_fusion = self.diem(gradient, ir_fusion)
        ir_fusion = self.ir_fusion_Enhancement(ir_fusion)

        kv_feature = self.conv_kv_feature(feature)
        k_feature, v_feature = torch.split(
            kv_feature, self.inchannels, dim=1)
        k_feature = self._transpose_for_scores(k_feature)
        v_feature = self._transpose_for_scores(v_feature)

        q_ir_fusion = self.conv_q_ir_fusion(ir_fusion)
        q_ir_fusion = self._transpose_for_scores(q_ir_fusion)

        attention_ir = torch.matmul(
            q_ir_fusion, k_feature.transpose(-1, -2))
        attention_ir = attention_ir / math.sqrt(self.attention_head_size)
        attention_probs_ir = nn.Softmax(dim=-1)(attention_ir)
        ctx_layer_ir = torch.matmul(attention_probs_ir, v_feature)
        ctx_layer_ir = ctx_layer_ir.permute(0, 2, 1, 3).contiguous()

        combined_for_gate = torch.cat([ctx_layer_ir, feature], dim=1)
        gate = torch.sigmoid(self.conv_gate(combined_for_gate))
        fused_features = gate * ctx_layer_ir + feature

        local_feature = self.resdiual_block(feature)
        output = self.outconv(
            torch.cat([local_feature, fused_features], dim=1)) + feature

        return output, ir_fusion


class de_cross_attention(nn.Module):
    """Decoder cross-attention with spatial augmentation.

    Applies multi-scale convolution, deformable spatial augmentation,
    and local context refinement in parallel, then fuses branches.

    Args:
        in_channels: Number of channels.
    """

    def __init__(self, in_channels: int) -> None:
        super(de_cross_attention, self).__init__()
        self.inchannels = in_channels
        self.postprocess = SpatialAugmentModel(nf=in_channels)
        self.outconv = nn.Conv2d(
            in_channels * 3, in_channels, 3, 1, 1, bias=True)

        num_blocks = 6
        self.multi_blocks = nn.ModuleList([
            MultiConvBlock(in_channels) for _ in range(num_blocks)])
        self.resdiual_block = LocalContextBlock(nc=in_channels)

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        local_feature = feature
        for multi_block in self.multi_blocks:
            local_feature = multi_block(local_feature)

        fine_feature = self.postprocess(feature)
        local_feature2 = self.resdiual_block(feature)

        output = self.outconv(torch.cat(
            [local_feature, local_feature2, fine_feature], dim=1))
        return output + feature


class SpatialAugmentModel(nn.Module):
    """Spatial augmentation via deformable dilated convolutions.

    Args:
        nf: Number of feature channels.
    """

    def __init__(self, nf: int = 16) -> None:
        super(SpatialAugmentModel, self).__init__()
        self.input_conv = nn.Conv2d(
            nf, nf, kernel_size=3, stride=1, padding=1, bias=True)
        self.spatialaugment1 = DeformableDilatedConv(
            in_channels=nf, out_channels=nf, dilation=2)
        self.spatialaugment2 = DeformableDilatedConv(
            in_channels=nf, out_channels=nf, dilation=2)
        self.output_conv = nn.Conv2d(
            nf, nf, kernel_size=3, stride=1, padding=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_conv(x)
        x = self.spatialaugment1(x)
        x = self.spatialaugment2(x)
        x = self.output_conv(x)
        return x


class DeformableDilatedConv(nn.Module):
    """Deformable dilated convolution with wavelet transform.

    Three parallel branches: dilated conv (d=2), dilated conv (d=4),
    and wavelet transform conv (WTConv2d). Outputs are concatenated
    and fused.

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels (unused; output = input).
        dilation: Base dilation (unused; hard-coded).
    """

    def __init__(self, in_channels: int, out_channels: int,
                 dilation: int = 2) -> None:
        super(DeformableDilatedConv, self).__init__()
        self.dilated_conv = nn.Conv2d(
            in_channels, out_channels, kernel_size=3,
            dilation=2, padding=2)
        self.dilated_conv3 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3,
            dilation=4, padding=4)
        self.wtconv = WTConv2d(
            in_channels, out_channels, kernel_size=5, wt_levels=3)
        self.relu = nn.ReLU()
        self.fuseconv = nn.Conv2d(
            in_channels * 3, in_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x1 = self.relu(self.dilated_conv(x))
        x2 = self.relu(self.dilated_conv3(x))
        x3 = self.wtconv(x)
        x = self.fuseconv(torch.cat([x1, x2, x3], dim=1))
        return x + residual
