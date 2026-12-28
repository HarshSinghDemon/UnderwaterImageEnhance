import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import vgg16, VGG16_Weights


def _gaussian_window(size=11, sigma=1.5, channels=3):
    coords = torch.arange(size, dtype=torch.float32) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window = g[:, None] @ g[None, :]
    return window.expand(channels, 1, size, size).contiguous()


def ssim(x, y, window, c1=0.01 ** 2, c2=0.03 ** 2):
    """SSIM for images in [0, 1], computed in float32."""
    ch = x.shape[1]
    pad = window.shape[-1] // 2
    mu_x = F.conv2d(x, window, padding=pad, groups=ch)
    mu_y = F.conv2d(y, window, padding=pad, groups=ch)
    mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
    sigma_x = F.conv2d(x * x, window, padding=pad, groups=ch) - mu_x2
    sigma_y = F.conv2d(y * y, window, padding=pad, groups=ch) - mu_y2
    sigma_xy = F.conv2d(x * y, window, padding=pad, groups=ch) - mu_xy
    score = ((2 * mu_xy + c1) * (2 * sigma_xy + c2)) / ((mu_x2 + mu_y2 + c1) * (sigma_x + sigma_y + c2))
    return score.mean()


class EnhanceLoss(nn.Module):
    """
    L1                -> correct colours / brightness
    VGG perceptual    -> sharp, natural-looking textures (L1 alone gives blur)
    (1 - SSIM)        -> local structure / contrast

    All images are expected in [0, 1]. Call this OUTSIDE torch.autocast so the
    maths runs in float32 (that is what broke the old SSIM attempt).
    """

    def __init__(self, w_l1=1.0, w_perc=0.1, w_ssim=0.2):
        super().__init__()
        self.w_l1, self.w_perc, self.w_ssim = w_l1, w_perc, w_ssim

        vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features[:16].eval()  # up to relu3_3
        for p in vgg.parameters():
            p.requires_grad_(False)
        self.vgg = vgg

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.register_buffer("window", _gaussian_window())

    def train(self, mode=True):
        super().train(mode)
        self.vgg.eval()  # VGG is only a fixed feature extractor
        return self

    def forward(self, pred, target):
        pred, target = pred.float(), target.float()
        l1 = F.l1_loss(pred, target)
        total = self.w_l1 * l1
        parts = {"l1": l1.detach()}

        if self.w_perc > 0:
            p = (pred.clamp(0, 1) - self.mean) / self.std
            t = (target - self.mean) / self.std
            perc = F.l1_loss(self.vgg(p), self.vgg(t))
            total = total + self.w_perc * perc
            parts["perc"] = perc.detach()

        if self.w_ssim > 0:
            s = 1.0 - ssim(pred.clamp(0, 1), target, self.window)
            total = total + self.w_ssim * s
            parts["ssim_loss"] = s.detach()

        return total, parts