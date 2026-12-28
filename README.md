# 🌊 Underwater Image Enhancement using ResNet34-UNet

Deep learning image restoration pipeline that removes underwater color casts and haze using a **pre-trained ResNet34 encoder + U-Net decoder**, trained with a hybrid **L1 + VGG16 Perceptual + SSIM** loss and deployed with a **Streamlit** web interface.

## ✨ Highlights
- **Architecture:** ResNet34 encoder + U-Net decoder with skip connections (~24.4M params)
- **Loss:** `EnhanceLoss = 1.0·L1 + 0.1·VGG16-Perceptual + 0.2·SSIM`
- **Dataset:** UIEB (890 raw/reference image pairs)
- **Metrics:** **PSNR ~21.70 dB** | **SSIM ~0.88** | **Val L1 = 0.0710** *(run `python src/evaluate.py --tta` to verify exact values)*
- **Deployment:** Delta Inference preserves native resolution up to 1536px; Test-Time Augmentation (TTA) reduces artifacts; Mixed Precision (AMP) on RTX 4050.
- **Cross-platform:** Tested on Windows x64 (CUDA) and Windows ARM64 (CPU).

## 📂 Project Structure
```text
.
├── checkpoints/             # Trained model (best_unet.pth)
├── models/                  # ResNet34-UNet architecture
├── src/
│   ├── dataset.py           # RAM-cached UIEB loader + synchronized augmentation
│   ├── losses.py            # EnhanceLoss (L1 + VGG Perceptual + SSIM)
│   ├── train.py             # Training loop with AMP
│   ├── evaluate.py          # PSNR / SSIM evaluation with TTA
│   ├── inference.py         # Delta inference + TTA
│   └── download_data.py     # KaggleHub UIEB downloader
├── app.py                   # Streamlit web app
├── requirements.txt
├── .gitignore
└── README.md