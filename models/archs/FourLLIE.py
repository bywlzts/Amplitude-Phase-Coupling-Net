import functools
import models.archs.arch_util as arch_util
from models.archs.SFBlock import *
from models.archs.FourBlock import TwoStageBlock
from models.archs.FourierCom import OneStageBlock
import kornia
import torch.nn.functional as F
###############################
class FourLLIE(nn.Module):
    def __init__(self, nf=64):
        super(FourLLIE, self).__init__()
        # AMPLITUDE ENHANCEMENT
        self.FreNet = OneStageBlock(16)
        self.FreSpaNet = TwoStageBlock(nf)

    def forward(self, x, x_yCrBr):
        # AMPLITUDE ENHANCEMENT
        _, _, H, W = x.shape
        img_amp_enhanced, ymap, noise = self.FreNet(x, x_yCrBr)
        x_center = img_amp_enhanced
        rate = 2 ** 3
        pad_h = (rate - H % rate) % rate
        pad_w = (rate - W % rate) % rate
        if pad_h != 0 or pad_w != 0:
            x_center = F.pad(x_center, (0, pad_w, 0, pad_h), "reflect")
            x = F.pad(x, (0, pad_w, 0, pad_h), "reflect")
        x_fusion = torch.cat((x_center,x),dim=1)
        out_noise = self.FreSpaNet(x_fusion, ymap)
        out_noise = out_noise + x
        out_noise = out_noise[:, :, :H, :W]
        return out_noise, x_center, ymap, noise

