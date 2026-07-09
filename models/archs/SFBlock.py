import torch
import torch.nn as nn

class FourierTransBlock(nn.Module):
    def __init__(self, nc):
        super(FourierTransBlock, self).__init__()
        self.preconv = nn.Conv2d(nc, nc, 1, 1, 0)
        self.ampprocess = nn.Sequential(
            nn.Conv2d(nc, nc, 1, 1, 0),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(nc, nc, 1, 1, 0),
            nn.LeakyReLU(0.1, inplace=True)
        )
        self.phaprocess = nn.Sequential(
            nn.Conv2d(nc, nc, 1, 1, 0),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(nc, nc, 1, 1, 0),
            nn.LeakyReLU(0.1, inplace=True)
        )
    def forward(self, x):
        _, _, H, W = x.shape
        x_fourier = torch.fft.rfft2(self.preconv(x), norm='backward')
        amp = torch.abs(x_fourier)
        pha = torch.angle(x_fourier)
        amp = self.ampprocess(amp)
        pha = self.phaprocess(pha)
        real = amp * torch.cos(pha)
        imag = amp * torch.sin(pha)
        x_out = torch.complex(real, imag)
        x_out = torch.fft.irfft2(x_out, s=(H, W), norm='backward')
        return x_out+x

class SpaBlock(nn.Module):
    def __init__(self, nc):
        super(SpaBlock, self).__init__()
        self.block = nn.Sequential(
            nn.Conv2d(nc,nc,3,1,1),
            nn.LeakyReLU(0.1,inplace=True),
            nn.Conv2d(nc, nc, 3, 1, 1),
            nn.LeakyReLU(0.1, inplace=True))

    def forward(self, x):
        return x+self.block(x)

class NoiseBlock(nn.Module):
    def __init__(self, nc):
        super(NoiseBlock, self).__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(3, nc, 3, 1, 0),
            nn.ReLU(),
            nn.ReflectionPad2d(1),
            nn.Conv2d(nc, nc, 3, 1, 0),
            nn.ReLU(),
            nn.ReflectionPad2d(1),
            nn.Conv2d(nc, nc, 3, 1, 0),
            nn.ReLU(),
            nn.ReflectionPad2d(1),
            nn.Conv2d(nc, nc, 3, 1, 0),
            nn.ReLU(),
            nn.ReflectionPad2d(1),
            nn.Conv2d(nc, nc, 3, 1, 0),
            nn.ReLU(),
            nn.ReflectionPad2d(1),
            nn.Conv2d(nc, 3, 3, 1, 0),
            nn.ReLU()
        )
    def forward(self, input):
        return torch.sigmoid(self.block(input))

class ProcessBlockStageOne(nn.Module):
    def __init__(self, nc):
        super(ProcessBlockStageOne, self).__init__()
        self.fourier1 = FourierTransBlock(nc)
        self.spatial1 = SpaBlock(nc)
        self.frequency_spatial = nn.Conv2d(nc, nc, 3, 1, 1)
        self.spatial_frequency = nn.Conv2d(nc, nc, 3, 1, 1)
        self.fourier2 = FourierTransBlock(nc)
        self.spatial2 = SpaBlock(nc)
        self.frequency_spatial = nn.Conv2d(nc, nc, 3, 1, 1)
        self.spatial_frequency = nn.Conv2d(nc, nc, 3, 1, 1)
        self.fourier3 = FourierTransBlock(nc)
        self.spatial3 = SpaBlock(nc)
        self.frequency_spatial = nn.Conv2d(nc, nc, 3, 1, 1)
        self.spatial_frequency = nn.Conv2d(nc, nc, 3, 1, 1)
        self.spatial_frequency_bind = nn.Conv2d(2*nc,nc,1,1,0)

    def forward(self, x):
        x_ori = x
        x_fre1 = self.fourier1(x)
        x_spa1 = self.spatial1(x)
        x_fre1_bind = self.spatial_frequency(x_spa1) + x_fre1
        x_spa1_bind = self.frequency_spatial(x_fre1) + x_spa1
        x_fre2 = self.fourier1(x_fre1_bind)
        x_spa2 = self.spatial1(x_spa1_bind)
        x_fre2_bind = self.spatial_frequency(x_spa2) + x_fre2
        x_spa2_bind = self.frequency_spatial(x_fre2) + x_spa2
        x_fre3 = self.fourier1(x_fre2_bind)
        x_spa3 = self.spatial1(x_spa2_bind)
        x_fre3_bind = self.spatial_frequency(x_spa3) + x_fre3
        x_spa3_bind = self.frequency_spatial(x_fre3) + x_spa3
        x_cat = torch.cat([x_fre3_bind,x_spa3_bind],1)
        x_out = self.spatial_frequency_bind(x_cat)
        return x_out + x_ori

class StageOne(nn.Module):
    def __init__(self, nc):
        super(StageOne, self).__init__()
        self.conv0 = nn.Conv2d(3, nc, 1, 1, 0)
        self.process = nn.Sequential(
            ProcessBlockStageOne(nc),
            ProcessBlockStageOne(nc),
            ProcessBlockStageOne(nc),
        )
        self.convout = nn.Conv2d(nc,3,1,1,0)
        self.noise = NoiseBlock(nc)
    def forward(self, x):
        x_ori = x
        x = self.conv0(x)
        x = self.process(x)
        x = self.convout(x)
        x_noise = self.noise(x_ori)
        return  x + x_noise

#  **************************************************  Phase Two

class FreBlock(nn.Module):
    def __init__(self, nc):
        super(FreBlock, self).__init__()
        self.fpre = nn.Conv2d(nc, nc, 1, 1, 0)
        self.process1 = nn.Sequential(
            nn.Conv2d(nc, nc, 1, 1, 0),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(nc, nc, 1, 1, 0))
        self.process2 = nn.Sequential(
            nn.Conv2d(nc, nc, 1, 1, 0),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(nc, nc, 1, 1, 0))

    def forward(self, x):
        _, _, H, W = x.shape
        x_freq = torch.fft.rfft2(self.fpre(x), norm='backward')
        mag = torch.abs(x_freq)
        pha = torch.angle(x_freq)
        mag = self.process1(mag)
        pha = self.process2(pha)
        real = mag * torch.cos(pha)
        imag = mag * torch.sin(pha)
        x_out = torch.complex(real, imag)
        x_out = torch.fft.irfft2(x_out, s=(H, W), norm='backward')

        return x_out+x

class ProcessBlock(nn.Module):
    def __init__(self, in_nc, spatial = True):
        super(ProcessBlock,self).__init__()
        self.spatial = spatial
        self.spatial_process = SpaBlock(in_nc) if spatial else nn.Identity()
        self.frequency_process = FreBlock(in_nc)
        self.cat = nn.Conv2d(2*in_nc,in_nc,1,1,0) if spatial else nn.Conv2d(in_nc,in_nc,1,1,0)

    def forward(self, x):
        xori = x
        x_freq = self.frequency_process(x)
        x_spatial = self.spatial_process(x)
        xcat = torch.cat([x_spatial,x_freq],1)
        x_out = self.cat(xcat) if self.spatial else self.cat(x_freq)

        return x_out+xori

class SFNet(nn.Module):

    def __init__(self, nc,n=1):
        super(SFNet,self).__init__()

        self.conv1 = ProcessBlock(nc,spatial=False)
        self.conv2 = ProcessBlock(nc,spatial=False)
        self.conv3 = ProcessBlock(nc,spatial=False)
        self.conv4 = ProcessBlock(nc,spatial=False)
        self.conv5 = ProcessBlock(nc,spatial=False)

    def forward(self, x):
        x_ori = x
        x1 = self.conv1(x)
        x2 = self.conv2(x1)
        x3 = self.conv3(x2)
        x4 = self.conv4(x3)
        x5 = self.conv5(x4)
        xout = x_ori + x5
        return xout

#  **********************************************************************************************  U-Net

class U_net(nn.Module):

    def __init__(self, depth=[2, 2, 2, 2]):
        super(U_net, self).__init__()
        base_channel = 32
        # encoder
        self.Encoder = nn.ModuleList([
            BasicConv(base_channel, base_channel, 3, 1),
            nn.Sequential(*[RB(base_channel) for _ in range(depth[0])]),
            Down_scale(base_channel),
            BasicConv(base_channel * 2, base_channel * 2, 3, 1),
            nn.Sequential(*[RB(base_channel * 2) for _ in range(depth[1])]),
            Down_scale(base_channel * 2),
            BasicConv(base_channel * 4, base_channel * 4, 3, 1),
            nn.Sequential(*[RB(base_channel * 4) for _ in range(depth[2])]),
            Down_scale(base_channel * 4),
        ])
        # Middle
        self.middle = nn.Sequential(*[RB(base_channel * 8) for _ in range(depth[3])])
        # decoder
        self.Decoder = nn.ModuleList([
            Up_scale(base_channel * 8),
            BasicConv(base_channel * 8, base_channel * 4, 3, 1),
            nn.Sequential(*[RB(base_channel * 4) for _ in range(depth[2])]),
            Up_scale(base_channel * 4),
            BasicConv(base_channel * 4, base_channel * 2, 3, 1),
            nn.Sequential(*[RB(base_channel * 2) for _ in range(depth[1])]),
            Up_scale(base_channel * 2),
            BasicConv(base_channel * 2, base_channel, 3, 1),
            nn.Sequential(*[RB(base_channel) for _ in range(depth[0])]),
        ])
        # conv
        self.conv_first = BasicConv(1, base_channel, 3, 1)
        self.conv_last = nn.Conv2d(base_channel, 1, 3, 1, 1)

    def encoder(self, x):
        shortcuts = []
        for i in range(len(self.Encoder)):
            x = self.Encoder[i](x)
            if (i + 2) % 3 == 0:
                shortcuts.append(x)
        return x, shortcuts

    def decoder(self, x, shortcuts):
        for i in range(len(self.Decoder)):
            if (i + 2) % 3 == 0:
                index = len(shortcuts) - (i // 3 + 1)
                x = torch.cat([x, shortcuts[index]], 1)
            x = self.Decoder[i](x)
        return x

    def forward(self, x):
        #x = x[ :, 0:1, :, :,]
        x = self.conv_first(x)
        x, shortcuts = self.encoder(x)
        x = self.middle(x)
        x = self.decoder(x, shortcuts)
        x = self.conv_last(x)
        #y = (torch.tanh(x) + 1) / 2
        y = torch.sigmoid(x)
        return y

class RB(nn.Module):
    def __init__(self, channels):
        super(RB, self).__init__()
        self.layer_1 = nn.Conv2d(channels, channels, 3, 1)
        self.layer_2 = nn.Conv2d(channels, channels, 3, 1)

    def forward(self, x):
        y = self.layer_1(x)
        y = self.layer_2(y)
        return y + x

class RB(nn.Module):
    def __init__(self, channels):
        super(RB, self).__init__()
        self.layer_1 = BasicConv(channels, channels, 3, 1)
        self.layer_2 = BasicConv(channels, channels, 3, 1)

    def forward(self, x):
        y = self.layer_1(x)
        y = self.layer_2(y)
        return y + x

class Down_scale(nn.Module):
    def __init__(self, in_channel):
        super(Down_scale, self).__init__()
        self.main = BasicConv(in_channel, in_channel * 2, 3, 2)

    def forward(self, x):
        return self.main(x)

class Up_scale(nn.Module):
    def __init__(self, in_channel):
        super(Up_scale, self).__init__()
        self.main = BasicConv(in_channel, in_channel // 2, kernel_size=4, activation=True, stride=2, transpose=True)

    def forward(self, x):
        return self.main(x)

class BasicConv(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size, stride, bias=True, norm=True, activation=True, transpose=False):
        super(BasicConv, self).__init__()
        if bias and norm:
            bias = False

        padding = kernel_size // 2
        layers = list()
        if transpose:
            padding = kernel_size // 2 -1
            layers.append(nn.ConvTranspose2d(in_channel, out_channel, kernel_size, padding=padding, stride=stride, bias=bias))
        else:
            layers.append(
                nn.Conv2d(in_channel, out_channel, kernel_size, padding=padding, stride=stride, bias=bias))
        if norm:
            layers.append(nn.InstanceNorm2d(out_channel))
        if activation:
            layers.append(nn.GELU())
        self.main = nn.Sequential(*layers)

    def forward(self, x):
        return self.main(x)

