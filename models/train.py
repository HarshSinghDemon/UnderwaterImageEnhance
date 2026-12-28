# src/train.py
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.dataset import UIEBDataset
from models.unet import UNet

def train():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    train_ds = UIEBDataset("data/UIEB", split="train", img_size=256)
    val_ds   = UIEBDataset("data/UIEB", split="val",   img_size=256)
    train_dl = DataLoader(train_ds, batch_size=8, shuffle=True, num_workers=2)
    val_dl   = DataLoader(val_ds, batch_size=4, shuffle=False)

    model = UNet().to(device)
    criterion = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    writer = SummaryWriter("runs/uie_experiment")
    best_val_loss = float("inf")

    for epoch in range(1, 101):
        model.train()
        train_loss = 0.0
        for raw, ref in tqdm(train_dl, desc=f"Epoch {epoch} [Train]"):
            raw, ref = raw.to(device), ref.to(device)
            optimizer.zero_grad()
            pred = model(raw)
            loss = criterion(pred, ref)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        avg_train = train_loss / len(train_dl)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for raw, ref in val_dl:
                raw, ref = raw.to(device), ref.to(device)
                pred = model(raw)
                val_loss += criterion(pred, ref).item()
        avg_val = val_loss / len(val_dl)

        writer.add_scalar("Loss/train", avg_train, epoch)
        writer.add_scalar("Loss/val",   avg_val,   epoch)
        print(f"Epoch {epoch}: Train L1 = {avg_train:.4f}, Val L1 = {avg_val:.4f}")

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save(model.state_dict(), "checkpoints/best_unet.pth")
            print("  -> Saved new best model.")

if __name__ == "__main__":
    train()