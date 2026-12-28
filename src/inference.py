import argparse
import os
import sys

import cv2
import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT)
from models.unet import ResNetUNet

DEFAULT_CKPT = os.path.join(ROOT, "checkpoints", "best_unet.pth")


def load_model(ckpt_path=None, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = ResNetUNet(pretrained=False).to(device)  # weights come from the checkpoint
    model.load_state_dict(torch.load(ckpt_path or DEFAULT_CKPT, map_location=device))
    model.eval()
    return model, device


@torch.no_grad()
def predict_tensor(model, x, tta=False):
    """x: (B,3,H,W) in [0,1]. TTA = average with the horizontally flipped prediction."""
    out = model(x)
    if tta:
        out = 0.5 * (out + torch.flip(model(torch.flip(x, dims=[3])), dims=[3]))
    return out


@torch.no_grad()
def enhance(model, device, img_rgb, max_side=768, tta=False, keep_detail=True):
    """
    img_rgb: HxWx3 uint8. Returns HxWx3 uint8 at the ORIGINAL size.

    Big images are enhanced at <= max_side, then (keep_detail=True) only the
    *correction* is upscaled and added back onto the full-resolution original,
    so fine detail is never blurred by upscaling.
    """
    img_rgb = np.ascontiguousarray(img_rgb)
    h, w = img_rgb.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        small = cv2.resize(img_rgb, (max(1, round(w * scale)), max(1, round(h * scale))),
                           interpolation=cv2.INTER_AREA)
    else:
        small = img_rgb

    x = torch.from_numpy(np.ascontiguousarray(small)).permute(2, 0, 1).float().div(255.0)
    x = x.unsqueeze(0).to(device)
    out = predict_tensor(model, x, tta).squeeze(0).permute(1, 2, 0).float().cpu().numpy()

    if scale < 1.0:
        if keep_detail:
            small_f = small.astype(np.float32) / 255.0
            delta = cv2.resize(out - small_f, (w, h), interpolation=cv2.INTER_CUBIC)
            result = img_rgb.astype(np.float32) / 255.0 + delta
        else:
            result = cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)
    else:
        result = out
    return (np.clip(result, 0, 1) * 255.0 + 0.5).astype(np.uint8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="image file or folder")
    p.add_argument("--output", default=os.path.join(ROOT, "outputs"))
    p.add_argument("--ckpt", default=DEFAULT_CKPT)
    p.add_argument("--max-side", type=int, default=768)
    p.add_argument("--tta", action="store_true")
    args = p.parse_args()

    model, device = load_model(args.ckpt)
    os.makedirs(args.output, exist_ok=True)

    if os.path.isdir(args.input):
        paths = [os.path.join(args.input, f) for f in sorted(os.listdir(args.input))
                 if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))]
    else:
        paths = [args.input]

    for path in paths:
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if bgr is None:
            print(f"Skipping unreadable file: {path}")
            continue
        out = enhance(model, device, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), args.max_side, args.tta)
        name = os.path.splitext(os.path.basename(path))[0] + "_enhanced.png"
        cv2.imwrite(os.path.join(args.output, name), cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
        print(f"Saved {name}")


if __name__ == "__main__":
    main()