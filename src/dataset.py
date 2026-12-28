import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm


def _load(path, size):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


class UIEBDataset(Dataset):
    """
    All images are resized once to `cache_size` x `cache_size` and kept in RAM
    (about 1.4 GB for UIEB at 512), so there is no disk I/O during training.

    train: random crop (crop_size) + horizontal flip, applied identically to raw and ref.
           No rotation (it adds black corners) and no vertical flip (underwater
           scenes have a fixed "light comes from above" direction).
    val:   full cache_size image, no augmentation.

    Returns tensors in [0, 1].
    """

    def __init__(self, root_dir, split="train", cache_size=512, crop_size=320,
                 train_ratio=0.8, seed=42):
        raw_dir = os.path.join(root_dir, "raw-890")
        ref_dir = os.path.join(root_dir, "reference-890")
        self.split, self.cache_size, self.crop_size = split, cache_size, crop_size

        files = sorted(os.listdir(raw_dir))
        random.Random(seed).shuffle(files)  # fixed, reproducible split
        cut = int(train_ratio * len(files))
        files = files[:cut] if split == "train" else files[cut:]

        self.raw, self.ref = [], []
        for f in tqdm(files, desc=f"Caching {split} images"):
            self.raw.append(_load(os.path.join(raw_dir, f), cache_size))
            self.ref.append(_load(os.path.join(ref_dir, f), cache_size))
        self.files = files

    def __len__(self):
        return len(self.raw)

    def __getitem__(self, idx):
        raw, ref = self.raw[idx], self.ref[idx]

        if self.split == "train":
            c, s = self.crop_size, self.cache_size
            top, left = random.randint(0, s - c), random.randint(0, s - c)
            raw = raw[top:top + c, left:left + c]
            ref = ref[top:top + c, left:left + c]
            if random.random() < 0.5:
                raw, ref = raw[:, ::-1], ref[:, ::-1]

        def to_tensor(a):
            return torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).float().div_(255.0)

        return to_tensor(raw), to_tensor(ref)