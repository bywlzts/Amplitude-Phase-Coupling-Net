import torch
import torch.nn as nn
from models.archs.iclr.CDEM import CDEM_IR
from models.archs.iclr.MAFM import MAFM

class DIEMBlock(nn.Module):
    """
    输入:
        gradient:         [B, C, H, W]  当前层 origin Gradient 特征
        ir_fusion_prev:   [B, C, H, W]  上一层 IR 融合特征

    语义保持:
        ir_fusion_new  : 使用 origin_gradient 对 ir_fusion_prev 做引导（Q=gradient, KV=ir_fusion）
    """

    def __init__(self, dim, num_heads=4, reduction=8, bias=False):
        super(DIEMBlock, self).__init__()

        #  MAFM：做“origin ↔ fusion”的多维度对齐
        # IR 分支：origin_gradient ↔ ir_fusion_prev
        self.mafm_ir_side = MAFM(dim, reduction=reduction)

        # 对 ir_fusion 分支的增强
        self.cdem_ir_fusion = CDEM_IR(dim, num_heads=num_heads, bias=bias)

    def forward(self, gradient, ir_fusion_prev):
        """
        Returns:
            ir_fusion_new:   [B, C, H, W]
            grad_fusion_new: [B, C, H, W]
        """

        # ---------- 分支 1：生成新的 ir_fusion ----------
        # 1) 对齐 origin_gradient 和 ir_fusion_prev
        #    这里把 ir_fusion_prev 当成“载体”(x)，gradient 当成“外来信息”(y)，
        #    MAFM 会在通道+空间+像素上融合它们。
        ir_side_y = self.mafm_ir_side(ir_fusion_prev, gradient)  # [B, C, H, W]

        # 2) 用 origin_gradient 作为 Q，引导对齐后的 ir_fusion
        #    对应你原来的: Q = gradient, KV = ir_fusion
        ir_fusion_new = self.cdem_ir_fusion(
            x=gradient,       # Q: origin_gradient
            y=ir_side_y       # KV: 对齐后的 ir_fusion
        )  # [B, C, H, W]


        return ir_fusion_new

