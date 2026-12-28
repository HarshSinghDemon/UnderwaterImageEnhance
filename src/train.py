import argparse
import os
import sys

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import save_image
from tqdm import tqdm

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT)
from src.dataset import UIEBDataset
from src.losses import EnhanceLoss
from models.unet import ResNetUNet


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=6)
    p.add_argument("--crop", type=int, default=320)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--w-perc", type=float, default=0.1, help="perceptual loss weight")
    p.add_argument("--w-ssim", type=float, default=0.2, help="SSIM loss weight (0 disables)")
    p.add_argument("--resume", action="store_true", help="continue from checkpoints/last.pth")
    return p.parse_args()


def psnr_per_image(pred, ref):
    mse = ((pred - ref) ** 2).mean(dim=(1, 2, 3))
    return 10 * torch.log10(1.0 / mse.clamp_min(1e-10))


def train():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    print(f"Using device: {device}")

    ckpt_dir = os.path.join(ROOT, "checkpoints")
    sample_dir = os.path.join(ROOT, "outputs", "samples")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(sample_dir, exist_ok=True)
    data_root = os.path.join(ROOT, "data", "UIEB")

    train_ds = UIEBDataset(data_root, "train", crop_size=args.crop)
    val_ds = UIEBDataset(data_root, "val")
    # num_workers=0 on purpose: data is already in RAM, and Windows worker
    # processes would each copy the whole cache.
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=0, pin_memory=use_amp, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=0, pin_memory=use_amp)

    model = ResNetUNet(pretrained=True).to(device)
    criterion = EnhanceLoss(w_perc=args.w_perc, w_ssim=args.w_ssim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    writer = SummaryWriter(os.path.join(ROOT, "runs", "uie_resnet_unet"))

    start_epoch, best_psnr = 1, 0.0
    last_path = os.path.join(ckpt_dir, "last.pth")
    if args.resume and os.path.exists(last_path):
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch, best_psnr = state["epoch"] + 1, state["best_psnr"]
        print(f"Resumed from epoch {state['epoch']} (best val PSNR {best_psnr:.2f} dB)")

    for epoch in range(start_epoch, args.epochs + 1):
        # ---------------- train ----------------
        model.train()
        run = {"loss": 0.0, "l1": 0.0}
        for raw, ref in tqdm(train_dl, desc=f"Epoch {epoch}/{args.epochs} [train]"):
            raw, ref = raw.to(device, non_blocking=True), ref.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
                pred = model(raw)
            loss, parts = criterion(pred, ref)  # outside autocast -> float32

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            run["loss"] += loss.item()
            run["l1"] += parts["l1"].item()

        n_batches = len(train_dl)
        train_loss, train_l1 = run["loss"] / n_batches, run["l1"] / n_batches

        # ---------------- validate ----------------
        model.eval()
        l1_sum = psnr_sum = 0.0
        n = 0
        first_batch = None
        with torch.no_grad():
            for raw, ref in val_dl:
                raw, ref = raw.to(device), ref.to(device)
                with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
                    pred = model(raw)
                pred = pred.float().clamp(0, 1)
                l1_sum += (pred - ref).abs().mean(dim=(1, 2, 3)).sum().item()
                psnr_sum += psnr_per_image(pred, ref).sum().item()
                n += raw.size(0)
                if first_batch is None:
                    first_batch = (raw.cpu(), pred.cpu(), ref.cpu())
        val_l1, val_psnr = l1_sum / n, psnr_sum / n

        scheduler.step()
        lr_now = optimizer.param_groups[0]["lr"]

        writer.add_scalar("Loss/train_total", train_loss, epoch)
        writer.add_scalar("L1/train", train_l1, epoch)
        writer.add_scalar("L1/val", val_l1, epoch)
        writer.add_scalar("PSNR/val", val_psnr, epoch)
        writer.add_scalar("LR", lr_now, epoch)
        print(f"Epoch {epoch}: loss {train_loss:.4f} | train L1 {train_l1:.4f} | "
              f"val L1 {val_l1:.4f} | val PSNR {val_psnr:.2f} dB | lr {lr_now:.2e}")

        is_best = val_psnr > best_psnr
        if is_best:
            best_psnr = val_psnr
            torch.save(model.state_dict(), os.path.join(ckpt_dir, "best_unet.pth"))
            print("  -> Saved new best model.")

        if is_best or epoch % 5 == 0:
            raw, pred, ref = [t[:4] for t in first_batch]
            save_image(torch.cat([raw, pred, ref]),
                       os.path.join(sample_dir, f"epoch_{epoch:03d}.png"), nrow=raw.size(0))

        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "epoch": epoch, "best_psnr": best_psnr},
                   last_path)

    print(f"Done. Best val PSNR: {best_psnr:.2f} dB")


if __name__ == "__main__":
    train()