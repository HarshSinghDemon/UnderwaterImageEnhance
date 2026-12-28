import argparse
import os
import sys

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT)
from src.dataset import UIEBDataset
from src.inference import load_model, predict_tensor, DEFAULT_CKPT


def to_np(t):
    return t.squeeze(0).permute(1, 2, 0).cpu().numpy().astype(np.float64)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=DEFAULT_CKPT)
    p.add_argument("--tta", action="store_true", help="flip test-time augmentation")
    args = p.parse_args()

    model, device = load_model(args.ckpt)
    val_ds = UIEBDataset(os.path.join(ROOT, "data", "UIEB"), split="val")
    val_dl = DataLoader(val_ds, batch_size=1, shuffle=False)

    m = {"in_psnr": [], "in_ssim": [], "out_psnr": [], "out_ssim": []}
    with torch.no_grad():
        for raw, ref in tqdm(val_dl, desc="Evaluating"):
            raw, ref = raw.to(device), ref.to(device)
            pred = predict_tensor(model, raw, args.tta).clamp(0, 1)

            raw_np, ref_np, pred_np = to_np(raw), to_np(ref), to_np(pred)
            m["in_psnr"].append(psnr(ref_np, raw_np, data_range=1.0))
            m["in_ssim"].append(ssim(ref_np, raw_np, data_range=1.0, channel_axis=2))
            m["out_psnr"].append(psnr(ref_np, pred_np, data_range=1.0))
            m["out_ssim"].append(ssim(ref_np, pred_np, data_range=1.0, channel_axis=2))

    print(f"Raw input  -> PSNR {np.mean(m['in_psnr']):.2f} dB | SSIM {np.mean(m['in_ssim']):.4f}")
    print(f"Enhanced   -> PSNR {np.mean(m['out_psnr']):.2f} dB | SSIM {np.mean(m['out_ssim']):.4f}")


if __name__ == "__main__":
    main()