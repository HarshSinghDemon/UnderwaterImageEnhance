# src/download_data.py
import kagglehub
import os
import shutil

def download_uieb():
    print("Downloading UIEB dataset from Kaggle...")
    # This downloads the dataset to a local cache and returns the path
    path = kagglehub.dataset_download("ohmahler91/uieb-dataset")
    print(f"Dataset downloaded to: {path}")

    # The downloaded folder contains a 'UIEB' directory with raw-890 and reference-890
    # We want to copy it into our project's data/ folder for easy access
    source_dir = os.path.join(path, "UIEB")
    target_dir = os.path.join("data", "UIEB")

    if os.path.exists(target_dir):
        print(f"Target directory {target_dir} already exists. Skipping copy.")
    else:
        shutil.copytree(source_dir, target_dir)
        print(f"Dataset copied to: {target_dir}")

    # Verify the structure
    raw_dir = os.path.join(target_dir, "raw-890")
    ref_dir = os.path.join(target_dir, "reference-890")
    if os.path.exists(raw_dir) and os.path.exists(ref_dir):
        print(f"Verification successful. Found {len(os.listdir(raw_dir))} raw images and {len(os.listdir(ref_dir))} reference images.")
    else:
        print("Verification failed. Please check the dataset structure.")

if __name__ == "__main__":
    download_uieb()