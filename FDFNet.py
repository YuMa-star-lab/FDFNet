import torch

from .torch_wavelets import DWT_2D, IDWT_2D
import torch.nn.functional as F
from .SFFB import *


class WaveDownampler(nn.Module):
    def __init__(self, in_channels):
        super().__init__()

        self.dwt = DWT_2D(wave='haar')
        # 四个分量颜色处理
        self.conv_first_ll = nn.Conv2d(in_channels, in_channels * 4, kernel_size=1, stride=1, padding=0, bias=False)
        self.conv_first_lh = nn.Conv2d(in_channels, in_channels * 4, kernel_size=1, stride=1, padding=0, bias=False)
        self.conv_first_hl = nn.Conv2d(in_channels, in_channels * 4, kernel_size=1, stride=1, padding=0, bias=False)
        self.conv_first_hh = nn.Conv2d(in_channels, in_channels * 4, kernel_size=1, stride=1, padding=0, bias=False)

        self.instance_ll = nn.InstanceNorm2d(in_channels * 4, affine=True)
        self.instance_lh = nn.InstanceNorm2d(in_channels * 4, affine=True)
        self.instance_hl = nn.InstanceNorm2d(in_channels * 4, affine=True)
        self.instance_hh = nn.InstanceNorm2d(in_channels * 4, affine=True)

        self.conv_out_ll = nn.Conv2d(in_channels * 4, in_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.conv_out_lh = nn.Conv2d(in_channels * 4, in_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.conv_out_hl = nn.Conv2d(in_channels * 4, in_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.conv_out_hh = nn.Conv2d(in_channels * 4, in_channels, kernel_size=1, stride=1, padding=0, bias=False)

        # 细节特征捕获
        self.relu = nn.ReLU(inplace=True)
        self.tanh = nn.Tanh()
        self.refine2 = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1)
        self.conv1010 = nn.Conv2d(in_channels, 1, kernel_size=1, stride=1, padding=0)  # 1mm
        self.conv1020 = nn.Conv2d(in_channels, 1, kernel_size=1, stride=1, padding=0)  # 1mm
        self.conv1030 = nn.Conv2d(in_channels, 1, kernel_size=1, stride=1, padding=0)  # 1mm
        self.refine3 = nn.Conv2d(in_channels + 3, in_channels, kernel_size=3, stride=1, padding=1)
        self.upsample = F.upsample_nearest

        # 利用傅立叶变换实现信息交互
        self.FRDB = FourierUnit(in_channels * 4, in_channels * 4)
        # self.gn = nn.GroupNorm(num_groups=8, num_channels=in_channels * 4)

        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels * 4, in_channels * 4 // 2, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels * 4 // 2, in_channels * 4, kernel_size=1),
            nn.Sigmoid()
        )
        self.gelu = nn.GELU()
        self.pw = nn.Conv2d(in_channels * 4, in_channels * 4, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        x = self.dwt(x)
        x_ll, x_lh, x_hl, x_hh = x.chunk(4, dim=1)

        # Albation one:

        x_ll = self.conv_first_ll(x_ll)
        x_lh = self.conv_first_lh(x_lh)
        x_hl = self.conv_first_hl(x_hl)
        x_hh = self.conv_first_hh(x_hh)

        x_ll = self.instance_ll(x_ll)
        x_lh = self.instance_lh(x_lh)
        x_hl = self.instance_hh(x_hl)
        x_hh = self.instance_hh(x_hh)

        x_ll = self.conv_out_ll(x_ll)
        x_lh = self.conv_out_lh(x_lh)
        x_hl = self.conv_out_hl(x_hl)
        x_hh = self.conv_out_hh(x_hh)

        x_bands = torch.cat([x_ll, x_lh, x_hl, x_hh], dim=1)

        mix = x_bands

        # 利用傅立叶变换实现信息交互
        # Albation two:
        mix = self.FRDB(mix)
        # Albation three:
        mix = self.gelu(mix)
        mix = self.ca(mix) * mix

        mix = self.pw(mix) + x

        return mix


class BotteBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()

        self.conv_first_ll = nn.Conv2d(in_channels, in_channels * 4, kernel_size=1, stride=1, padding=0, bias=False)
        self.conv_first_lh = nn.Conv2d(in_channels, in_channels * 4, kernel_size=1, stride=1, padding=0, bias=False)
        self.conv_first_hl = nn.Conv2d(in_channels, in_channels * 4, kernel_size=1, stride=1, padding=0, bias=False)
        self.conv_first_hh = nn.Conv2d(in_channels, in_channels * 4, kernel_size=1, stride=1, padding=0, bias=False)

        self.instance_ll = nn.InstanceNorm2d(in_channels * 4, affine=True)
        self.instance_lh = nn.InstanceNorm2d(in_channels * 4, affine=True)
        self.instance_hl = nn.InstanceNorm2d(in_channels * 4, affine=True)
        self.instance_hh = nn.InstanceNorm2d(in_channels * 4, affine=True)

        self.conv_out_ll = nn.Conv2d(in_channels * 4, in_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.conv_out_lh = nn.Conv2d(in_channels * 4, in_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.conv_out_hl = nn.Conv2d(in_channels * 4, in_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.conv_out_hh = nn.Conv2d(in_channels * 4, in_channels, kernel_size=1, stride=1, padding=0, bias=False)

        # 细节特征捕获
        self.relu = nn.ReLU(inplace=True)
        self.tanh = nn.Tanh()
        self.refine2 = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1)
        self.conv1010 = nn.Conv2d(in_channels, 1, kernel_size=1, stride=1, padding=0)  # 1mm
        self.conv1020 = nn.Conv2d(in_channels, 1, kernel_size=1, stride=1, padding=0)  # 1mm
        self.conv1030 = nn.Conv2d(in_channels, 1, kernel_size=1, stride=1, padding=0)  # 1mm
        self.refine3 = nn.Conv2d(in_channels + 3, in_channels, kernel_size=3, stride=1, padding=1)
        self.upsample = F.upsample_nearest

        # 利用傅立叶变换实现信息交互
        self.FRDB = FourierUnit(in_channels * 4, in_channels * 4)

        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels * 4, in_channels * 4 // 2, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels * 4 // 2, in_channels * 4, kernel_size=1),
            nn.Sigmoid()
        )
        self.gelu = nn.GELU()
        self.pw = nn.Conv2d(in_channels * 4, in_channels * 4, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        x_ll, x_lh, x_hl, x_hh = x.chunk(4, dim=1)

        # Albation one:

        x_ll = self.conv_first_ll(x_ll)
        x_lh = self.conv_first_lh(x_lh)
        x_hl = self.conv_first_hl(x_hl)
        x_hh = self.conv_first_hh(x_hh)

        x_ll = self.instance_ll(x_ll)
        x_lh = self.instance_lh(x_lh)
        x_hl = self.instance_hh(x_hl)
        x_hh = self.instance_hh(x_hh)

        x_ll = self.conv_out_ll(x_ll)
        x_lh = self.conv_out_lh(x_lh)
        x_hl = self.conv_out_hl(x_hl)
        x_hh = self.conv_out_hh(x_hh)

        x_bands = torch.cat([x_ll, x_lh, x_hl, x_hh], dim=1)

        mix = x_bands
        # 利用傅立叶变换实现信息交互
        # Albation two:
        mix = self.FRDB(mix)
        # Albation three:
        mix = self.gelu(mix)
        mix = self.ca(mix) * mix

        mix = self.pw(mix) + x
        return mix


class WaveUpsampler(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.idwt = IDWT_2D(wave='haar')
        # 四个分量颜色处理
        self.conv_first_ll = nn.Conv2d(in_channels, in_channels * 4, kernel_size=1, stride=1, padding=0, bias=False)
        self.conv_first_lh = nn.Conv2d(in_channels, in_channels * 4, kernel_size=1, stride=1, padding=0, bias=False)
        self.conv_first_hl = nn.Conv2d(in_channels, in_channels * 4, kernel_size=1, stride=1, padding=0, bias=False)
        self.conv_first_hh = nn.Conv2d(in_channels, in_channels * 4, kernel_size=1, stride=1, padding=0, bias=False)

        self.instance_ll = nn.InstanceNorm2d(in_channels * 4, affine=True)
        self.instance_lh = nn.InstanceNorm2d(in_channels * 4, affine=True)
        self.instance_hl = nn.InstanceNorm2d(in_channels * 4, affine=True)
        self.instance_hh = nn.InstanceNorm2d(in_channels * 4, affine=True)

        self.conv_out_ll = nn.Conv2d(in_channels * 4, in_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.conv_out_lh = nn.Conv2d(in_channels * 4, in_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.conv_out_hl = nn.Conv2d(in_channels * 4, in_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.conv_out_hh = nn.Conv2d(in_channels * 4, in_channels, kernel_size=1, stride=1, padding=0, bias=False)

        # 细节特征捕获
        self.relu = nn.ReLU(inplace=True)
        self.tanh = nn.Tanh()
        self.refine2 = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1)
        self.conv1010 = nn.Conv2d(in_channels, 1, kernel_size=1, stride=1, padding=0)  # 1mm
        self.conv1020 = nn.Conv2d(in_channels, 1, kernel_size=1, stride=1, padding=0)  # 1mm
        self.conv1030 = nn.Conv2d(in_channels, 1, kernel_size=1, stride=1, padding=0)  # 1mm
        self.refine3 = nn.Conv2d(in_channels + 3, in_channels, kernel_size=3, stride=1, padding=1)
        self.dosample = F.interpolate

        # 利用傅立叶变换实现信息交互
        self.FRDB = FourierUnit(in_channels * 4, in_channels * 4)

        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels * 4, in_channels * 4 // 2, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels * 4 // 2, in_channels * 4, kernel_size=1),
            nn.Sigmoid()
        )
        self.gelu = nn.GELU()
        self.pw = nn.Conv2d(in_channels * 4, in_channels * 4, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        x_ll, x_lh, x_hl, x_hh = x.chunk(4, dim=1)

        # Albation one:
        x_ll = self.conv_first_ll(x_ll)
        x_lh = self.conv_first_lh(x_lh)
        x_hl = self.conv_first_hl(x_hl)
        x_hh = self.conv_first_hh(x_hh)

        x_ll = self.instance_ll(x_ll)
        x_lh = self.instance_lh(x_lh)
        x_hl = self.instance_hh(x_hl)
        x_hh = self.instance_hh(x_hh)

        x_ll = self.conv_out_ll(x_ll)
        x_lh = self.conv_out_lh(x_lh)
        x_hl = self.conv_out_hl(x_hl)
        x_hh = self.conv_out_hh(x_hh)

        x_bands = torch.cat([x_ll, x_lh, x_hl, x_hh], dim=1)

        mix = x_bands
        # Albation two:
        mix = self.FRDB(mix)
        # Albation three:
        mix = self.gelu(mix)
        mix = self.ca(mix) * mix

        mix = self.pw(mix) + x

        x = self.idwt(mix)
        return x


class FDFNet(nn.Module):
    def __init__(self, input_nc=3, output_nc=32):
        super(FDFNet, self).__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(input_nc, output_nc, kernel_size=1, padding=0)
        )

        self.down1 = nn.Sequential(
            WaveDownampler(in_channels=output_nc)
        )

        self.down2 = nn.Sequential(
            WaveDownampler(output_nc * 4)
        )

        self.bottleneck = nn.Sequential(
            BotteBlock(output_nc * 4)
        )

        self.up1 = nn.Sequential(
            WaveUpsampler(output_nc * 4)
        )

        self.up2 = nn.Sequential(
            WaveUpsampler(output_nc)
        )
        self.conv3 = nn.Conv2d(output_nc, input_nc, 1, 1, bias=True)

        self.Sig = nn.Sigmoid()

    def forward(self, input):
        x_0 = self.conv(input)

        x_down1 = self.down1(x_0)

        x_down2 = self.down2(x_down1)

        x = self.bottleneck(x_down2)

        x_up1 = self.up1(x) + x_down1

        x_up2 = self.up2(x_up1)

        out1 = self.conv3(x_up2)
        out = self.Sig(out1)

        return out, x_0, x_down1, x_down2, x, x_up1, x_up2, out1


if __name__ == '__main__':
    model = FDFNet(input_nc=3, output_nc=32)
    input = torch.randn(1, 3, 256, 256)
    out = model(input)
    print(out[0].shape)
