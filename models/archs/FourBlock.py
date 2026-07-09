import torch
import torch.nn as nn

################################################## STAGE ONE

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

class ProcessBlockOneStage(nn.Module):
    def __init__(self, nf):
        super(ProcessBlockOneStage, self).__init__()
        self.fourier_block = FourierTransBlock(nf)
    def forward(self, x):
        x = self.fourier_block(x)
        return x

class OneStageBlock2(nn.Module):
    def __init__(self, nf):
        super(OneStageBlock2, self).__init__()
        self.u_net = U_net()
        self.n_net = NoiseBlock(nf)
        self.conv0 = nn.Sequential(
            nn.Conv2d(3, nf, 1, 1, 0),
            ProcessBlockOneStage(nf),
        )
        self.conv1 = ProcessBlockOneStage(nf)
        self.conv2 = ProcessBlockOneStage(nf)
        self.conv3 = ProcessBlockOneStage(nf)
        self.conv4 = nn.Sequential(
            ProcessBlockOneStage(nf * 2),
            nn.Conv2d(nf * 2, nf, 1, 1, 0),
        )
        self.conv5 = nn.Sequential(
            ProcessBlockOneStage(nf * 2),
            nn.Conv2d(nf * 2, nf, 1, 1, 0),
        )
        self.convout = nn.Sequential(
            ProcessBlockOneStage(nf * 2),
            nn.Conv2d(nf * 2, 3, 1, 1, 0),
        )

    def forward(self, x, x_y):
        y_map = self.u_net(x_y)
        noise = self.n_net(x)
        x = self.conv0(x)
        x1 = self.conv1(x)
        x2 = self.conv2(x1)
        x3 = self.conv3(x2)
        x4 = self.conv4(torch.cat((x2, x3), dim=1))
        x5 = self.conv5(torch.cat((x1, x4), dim=1))
        xout = self.convout(torch.cat((x, x5), dim=1))
        xout = xout + noise
        return xout, y_map, noise

################################################## STAGE TWO

class LocalContextBlock(nn.Module):
    def __init__(self, nc):
        super(LocalContextBlock, self).__init__()
        self.conv1 = nn.Conv2d(nc,nc,3,1,1)
        self.conv2 = nn.Conv2d(nc * 2,nc,3,1,1)
        self.conv3 = nn.Conv2d(nc * 3,nc,3,1,1)
        self.lrelu = nn.LeakyReLU(0.1,inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat([x, x1], dim=1)))
        x3 = self.lrelu(self.conv3(torch.cat([x, x1, x2], dim=1)))
        return x3 + x

class ProcessBlockTwoStage(nn.Module):
    def __init__(self, nc):
        super(ProcessBlockTwoStage, self).__init__()
        self.fre = FourierTransBlock(nc)
        self.spa = LocalContextBlock(nc)
        self.cat = nn.Conv2d(nc*2, nc, 1, 1, bias=True)
    def forward(self, x):
        x_fre = self.fre(x)
        x_spa = self.spa(x)
        x_cat = self.cat(torch.cat([x_fre, x_spa], dim=1))
        return x_cat + x

class DownYCrBrMap(nn.Module):
    def __init__(self, nf):
        super(DownYCrBrMap, self).__init__()
        self.map_down_1 = nn.Conv2d(1, nf, 3, 1, 1, bias=True)
        self.map_down_2 = nn.Conv2d(nf, nf, 3, 2, 1, bias=True)
        self.map_down_3 = nn.Conv2d(nf, nf, 3, 2, 1, bias=True)
        self.lrelu = nn.LeakyReLU(0.1, inplace=True)
    def forward(self, x):
        x1 = torch.sigmoid(self.map_down_1(x))
        x2 = torch.sigmoid(self.map_down_2(x1))
        x3 = torch.sigmoid(self.map_down_3(x2))
        return x1,x2,x3

class TwoStageBlock(nn.Module):
    def __init__(self, nf):
        super(TwoStageBlock, self).__init__()
        self.conv_down_1 = nn.Conv2d(3 * 2, nf, 3, 1, 1, bias=True)
        self.conv_down_2 = nn.Conv2d(nf, nf, 3, 2, 1, bias=True)
        self.conv_down_3 = nn.Conv2d(nf, nf, 3, 2, 1, bias=True)
        self.lrelu = nn.LeakyReLU(0.1, inplace=True)
        self.freCatSpa1 = ProcessBlockTwoStage(nf)
        self.freCatSpa2 = ProcessBlockTwoStage(nf)
        self.freCatSpa3 = ProcessBlockTwoStage(nf)
        self.freCatSpaBlock = nn.Sequential(
            ProcessBlockTwoStage(nf),
            ProcessBlockTwoStage(nf),
            ProcessBlockTwoStage(nf),
            ProcessBlockTwoStage(nf)
        )
        self.freCatSpa4 = ProcessBlockTwoStage(nf)
        self.freCatSpa5 = ProcessBlockTwoStage(nf)
        self.freCatSpa6 = ProcessBlockTwoStage(nf)
        self.mapDownScale1 = DownYCrBrMap(nf)
        self.upconv1 = nn.Conv2d(nf * 2, nf * 4, 3, 1, 1, bias=True)
        self.upconv2 = nn.Conv2d(nf * 2, nf * 4, 3, 1, 1, bias=True)
        self.pixel_shuffle = nn.PixelShuffle(2)
        self.HRconv = nn.Conv2d(nf * 2, nf, 3, 1, 1, bias=True)
        self.conv_last = nn.Conv2d(nf, 3, 3, 1, 1, bias=True)

    def forward(self, x, y):
        map_1, map_2, map_3 = self.mapDownScale1(y)
        fea_1 = self.lrelu(self.conv_down_1(x))
        fea_1 = self.freCatSpa1(fea_1) * map_1 + fea_1
        fea_2 = self.lrelu(self.conv_down_2(fea_1))
        fea_2 = self.freCatSpa2(fea_2) * map_2 + fea_2
        fea_3 = self.lrelu(self.conv_down_3(fea_2))
        fea_3 = self.freCatSpa3(fea_3) * map_3 + fea_3

        fea = self.freCatSpaBlock(fea_3)

        out = torch.cat([fea, fea_3], dim=1)
        out = self.lrelu(self.pixel_shuffle(self.upconv1(out)))
        out = self.freCatSpa4(out)

        out = torch.cat([out, fea_2], dim=1)
        out = self.lrelu(self.pixel_shuffle(self.upconv2(out)))
        out = self.freCatSpa5(out)

        out = torch.cat([out, fea_1], dim=1)
        out = self.lrelu(self.HRconv(out))
        out = self.freCatSpa6(out)
        out = self.conv_last(out)

        return out


class TwoStageBlock_v2(nn.Module):
    def __init__(self, nf):
        super(TwoStageBlock_v2, self).__init__()
        self.conv_down_1 = nn.Conv2d(3 * 2, nf, 3, 1, 1, bias=True)
        self.conv_down_2 = nn.Conv2d(nf, nf, 3, 2, 1, bias=True)
        self.conv_down_3 = nn.Conv2d(nf, nf, 3, 2, 1, bias=True)
        self.lrelu = nn.LeakyReLU(0.1, inplace=True)
        self.freCatSpaBlock = nn.Sequential(
            ProcessBlockTwoStage(nf),
            ProcessBlockTwoStage(nf),
            ProcessBlockTwoStage(nf),
            ProcessBlockTwoStage(nf),
            ProcessBlockTwoStage(nf),
            ProcessBlockTwoStage(nf)
        )
        self.mapDownScale1 = DownYCrBrMap(nf)
        self.upconv1 = nn.Conv2d(nf * 2, nf * 4, 3, 1, 1, bias=True)
        self.upconv2 = nn.Conv2d(nf * 2, nf * 4, 3, 1, 1, bias=True)
        self.pixel_shuffle = nn.PixelShuffle(2)
        self.HRconv = nn.Conv2d(nf * 2, nf, 3, 1, 1, bias=True)
        self.conv_last = nn.Conv2d(nf, 3, 3, 1, 1, bias=True)

    def forward(self, x, y):
        map_1, map_2, map_3 = self.mapDownScale1(y)
        fea_1 = self.lrelu(self.conv_down_1(x))
        fea_2 = self.lrelu(self.conv_down_2(fea_1))
        fea_3 = self.lrelu(self.conv_down_3(fea_2))
        fea = self.freCatSpaBlock(fea_3)
        fea = fea * map_3 + fea
        out = torch.cat([fea, fea_3], dim=1)
        out = self.lrelu(self.pixel_shuffle(self.upconv1(out)))

        out = out * map_2 + out
        out = torch.cat([out, fea_2], dim=1)
        out = self.lrelu(self.pixel_shuffle(self.upconv2(out)))

        out = out * map_1 + out
        out = torch.cat([out, fea_1], dim=1)
        out = self.lrelu(self.HRconv(out))


        out = self.conv_last(out)

        return out


