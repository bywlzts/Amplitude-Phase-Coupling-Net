import torch
import torch.nn as nn
from einops import rearrange
from models.archs.iclr.transformer_utils import *


class CDEM(nn.Module):
    def __init__(self, dim, num_heads, bias):
        super(CDEM, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.q = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.q_dwconv = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=bias)
        self.kv = nn.Conv2d(dim, dim * 2, kernel_size=1, bias=bias)
        self.kv_dwconv = nn.Conv2d(dim * 2, dim * 2, kernel_size=3, stride=1, padding=1, groups=dim * 2, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

        self.linear = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

        # ⭐ FFN 从 dim*4 缩到 dim*2，显存和算力直接减半
        hidden_dim = dim * 2
        self.ffn = nn.Sequential(
            nn.Conv2d(dim, hidden_dim, kernel_size=1, bias=bias),
            nn.GELU(),
            nn.Conv2d(hidden_dim, dim, kernel_size=1, bias=bias)
        )

        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.beta = nn.Parameter(torch.tensor(0.5))
        self.gamma = nn.Parameter(torch.tensor(0.5))
        self.delta = nn.Parameter(torch.tensor(0.5))

    def forward(self, x, y):
        b, c, h, w = x.shape

        q = self.q_dwconv(self.q(x))
        kv = self.kv_dwconv(self.kv(y))
        k, v = kv.chunk(2, dim=1)

        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = torch.nn.functional.softmax(attn, dim=-1)

        z_t = (attn @ v)
        z_t = rearrange(z_t, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)

        t_prime = self.linear(z_t)  # T'_T
        t_1 = self.beta * t_prime + self.alpha * y

        ffn_out = self.ffn(t_1)
        t_2 = self.gamma * t_1 + self.delta * ffn_out

        t_2 = self.project_out(t_2)
        return t_2



class MFEM(nn.Module):
    def __init__(self, dim, ffn_expansion_factor=1.5, bias=False):
        """
        轻量版 MFEM:
        - 只保留一条分支
        - hidden_features 从 2.66*dim 降到 1.5*dim（你也可以再往下调）
        """
        super(MFEM, self).__init__()

        hidden_features = int(dim * ffn_expansion_factor)

        self.branch = nn.Sequential(
            nn.Conv2d(dim, hidden_features, kernel_size=1, bias=bias),
            # depthwise 3x3
            nn.Conv2d(
                hidden_features, hidden_features,
                kernel_size=3, stride=1, padding=1,
                groups=hidden_features, bias=bias
            ),
            nn.ReLU(inplace=True),
            # 再来一个稍微大一点的感受野（可选），你显存紧的话也可以删掉这一行
            nn.Conv2d(
                hidden_features, hidden_features,
                kernel_size=3, stride=1, padding=2, dilation=2,
                groups=hidden_features, bias=bias
            ),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias),
        )

    def forward(self, x):
        return self.branch(x)



class CDEM_IR(nn.Module):
    def __init__(self, dim, num_heads, bias=False):
        super(CDEM_IR, self).__init__()
        self.gdfn = MFEM(dim)
        self.norm = LayerNorm(dim)
        self.ffn = CDEM(dim, num_heads, bias)

    def forward(self, x, y):
        x = x + self.ffn(self.norm(x), self.norm(y))
        x = x + self.gdfn(self.norm(x))
        return x

