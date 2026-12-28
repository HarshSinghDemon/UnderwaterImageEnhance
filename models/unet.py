import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet34, ResNet34_Weights


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_ch, out_ch):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class DecoderBlock(nn.Module):
    """Upsample -> concat skip -> two convs."""

    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            ConvBNReLU(in_ch + skip_ch, out_ch),
            ConvBNReLU(out_ch, out_ch),
        )

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class GlobalContext(nn.Module):
    """Lets the bottleneck see the whole image. Colour cast is a global property."""

    def __init__(self, ch):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Conv2d(ch, ch // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch // 4, ch, 1),
        )

    def forward(self, x):
        return x + self.fc(F.adaptive_avg_pool2d(x, 1))


class ResNetUNet(nn.Module):
    """
    U-Net with an ImageNet-pretrained ResNet34 encoder.

    Input / output are RGB in [0, 1]. The network predicts a correction that is
    ADDED to the input (residual learning), so it starts as an identity mapping
    and only has to learn "what to fix" instead of redrawing the whole image.
    Any input size works (it is padded internally to a multiple of 32).
    """

    def __init__(self, pretrained=True):
        super().__init__()
        enc = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)  # 64  @ 1/2
        self.pool = enc.maxpool
        self.layer1 = enc.layer1  # 64  @ 1/4
        self.layer2 = enc.layer2  # 128 @ 1/8
        self.layer3 = enc.layer3  # 256 @ 1/16
        self.layer4 = enc.layer4  # 512 @ 1/32

        self.context = GlobalContext(512)

        self.dec4 = DecoderBlock(512, 256, 256)  # 1/16
        self.dec3 = DecoderBlock(256, 128, 128)  # 1/8
        self.dec2 = DecoderBlock(128, 64, 64)    # 1/4
        self.dec1 = DecoderBlock(64, 64, 64)     # 1/2
        self.dec0 = DecoderBlock(64, 3, 32)      # full res (skip = raw input)

        self.head = nn.Conv2d(32, 3, 3, padding=1)
        nn.init.zeros_(self.head.weight)  # start as identity
        nn.init.zeros_(self.head.bias)

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        h, w = x.shape[-2:]
        pad_h, pad_w = (32 - h % 32) % 32, (32 - w % 32) % 32
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")

        xn = (x - self.mean) / self.std
        s0 = self.stem(xn)
        s1 = self.layer1(self.pool(s0))
        s2 = self.layer2(s1)
        s3 = self.layer3(s2)
        s4 = self.context(self.layer4(s3))

        d = self.dec4(s4, s3)
        d = self.dec3(d, s2)
        d = self.dec2(d, s1)
        d = self.dec1(d, s0)
        d = self.dec0(d, x)

        out = x + self.head(d)
        return out[..., :h, :w]