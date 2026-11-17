from ast import literal_eval
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

cv2.setNumThreads(0)

CLASS_NAMES = [
    "Cheops",
    "LisaPathfinder",
    "ObservationSat1",
    "Proba2",
    "Proba3",
    "Proba3ocs",
    "Smart1",
    "Soho",
    "VenusExpress",
    "XMM Newton",
]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}

SEG_CLASSES = ["background", "body", "solar_panel"]
NUM_SEG_CLASSES = len(SEG_CLASSES)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def decode_mask(mask_rgb: np.ndarray, threshold: int = 127) -> np.ndarray:
    """RGB colour mask (H, W, 3) -> label map (H, W) uint8 {0 bg, 1 body, 2 panel}."""
    red = mask_rgb[..., 0].astype(np.int16)
    blue = mask_rgb[..., 2].astype(np.int16)
    labels = np.zeros(mask_rgb.shape[:2], dtype=np.uint8)
    is_red = red > threshold
    is_blue = blue > threshold
    labels[is_red] = 1
    labels[is_blue] = 2
    both = is_red & is_blue
    labels[both] = np.where(red[both] >= blue[both], 1, 2)
    return labels


def _read_rgb(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


class SparkDataset(Dataset):
    def __init__(self, root="data", split="train", transform=None, load_mask=True):
        if split not in ("train", "val", "test"):
            raise ValueError(f"split must be train/val/test, got {split!r}")
        
        self.root = Path(root)
        self.split = split
        self.transform = transform
        self.load_mask = load_mask

        if split == "test":
            base = self.root / "stream-1"
            df = pd.read_csv(base / "test.csv")
            df = df.rename(columns={"filename": "image", "maskname": "mask",
                                    "class": "cls", "bbox": "bbox"})
            self.image_paths = [base / "images" / n for n in df["image"]]
            self.mask_paths = [base / "masks" / n for n in df["mask"]]
        else:
            base = self.root / "stream-1-train-val"
            df = pd.read_csv(base / f"{split}.csv")
            df = df.rename(columns={"Image name": "image", "Mask name": "mask",
                                    "Class": "cls", "Bounding box": "bbox"})
            self.image_paths = [base / "images" / c / split / n
                                for c, n in zip(df["cls"], df["image"])]
            self.mask_paths = [base / "mask" / c / split / n
                               for c, n in zip(df["cls"], df["mask"])]

        self.names = df["image"].tolist()
        self.labels = [CLASS_TO_IDX[c] for c in df["cls"]]
        self.bboxes = np.array([literal_eval(b) for b in df["bbox"]], dtype=np.float32)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image = _read_rgb(self.image_paths[index])
        mask = decode_mask(_read_rgb(self.mask_paths[index])) if self.load_mask else None

        if self.transform is not None:
            if mask is not None:
                out = self.transform(image=image, mask=mask)
                image, mask = out["image"], out["mask"]
            else:
                image = self.transform(image=image)["image"]

        if image.dtype == np.uint8:  # no Normalize in transform
            image = image.astype(np.float32) / 255.0

        sample = {
            "image": torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))),
            "label": torch.tensor(self.labels[index], dtype=torch.long),
            "bbox": torch.from_numpy(self.bboxes[index]),
            "name": self.names[index],
        }
        if mask is not None:
            sample["mask"] = torch.from_numpy(np.ascontiguousarray(mask)).long()
        return sample


def get_transforms(split, size=512):
    if split == "train":
        return A.Compose([
            A.Resize(size, size, interpolation=cv2.INTER_LINEAR,
                     mask_interpolation=cv2.INTER_NEAREST),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Affine(scale=(0.8, 1.2), translate_percent=(-0.1, 0.1), rotate=(-30, 30),
                     border_mode=cv2.BORDER_CONSTANT, fill=0, fill_mask=0, p=0.5),
            A.RandomBrightnessContrast(p=0.5),
            A.GaussNoise(p=0.2),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    return A.Compose([
        A.Resize(size, size, interpolation=cv2.INTER_LINEAR,
                 mask_interpolation=cv2.INTER_NEAREST),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_dataloaders(root="data", size=512, batch_size=8, num_workers=4,
                    splits=("train", "val")):
    loaders = {}
    for split in splits:
        ds = SparkDataset(root, split, transform=get_transforms(split, size))
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=(split == "train"),
            persistent_workers=num_workers > 0,
        )
    return loaders


if __name__ == "__main__":
    for split in ("train", "val", "test"):
        ds = SparkDataset("data", split, transform=get_transforms(split, 512))
        s = ds[0]
        print(f"{split:5s} n={len(ds):6d} image={tuple(s['image'].shape)} "
              f"mask={tuple(s['mask'].shape)} mask_vals={s['mask'].unique().tolist()} "
              f"label={CLASS_NAMES[s['label']]} bbox={s['bbox'].tolist()}")

    loaders = get_dataloaders("data", batch_size=4, num_workers=2, splits=("train",))
    batch = next(iter(loaders["train"]))
    print("batch:", batch["image"].shape, batch["image"].dtype,
          batch["mask"].shape, batch["mask"].dtype, batch["label"])
