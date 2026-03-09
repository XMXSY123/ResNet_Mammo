# -*- coding: utf-8 -*-
"""
BIRADS 五分类数据集：加载、预处理与划分（BIRADS 1–5）
针对乳腺影像特点：亮斑块 vs 网状结构，支持 CLAHE 与边缘锐化。
"""
import os
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image, ImageFilter
import torch

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


class CLAHETransform:
    """
    限制对比度自适应直方图均衡：增强局部对比，使「亮斑块」与「较暗网状」更易区分，
    利于 BIRADS 4（明显边界亮斑）与 1/3 的区分。
    """
    def __init__(self, clip_limit=2.0, tile_size=8):
        self.clip_limit = clip_limit
        self.tile_size = tile_size

    def __call__(self, img):
        if not HAS_CV2:
            return img
        img = np.array(img)
        if img.ndim == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        else:
            gray = img
        clahe = cv2.createCLAHE(clipLimit=self.clip_limit, tileGridSize=(self.tile_size, self.tile_size))
        eq = clahe.apply(gray)
        rgb = cv2.cvtColor(eq, cv2.COLOR_GRAY2RGB)
        return Image.fromarray(rgb)


class UnsharpMaskTransform:
    """
    非锐化掩膜：强化边缘，突出 BIRADS 4 中「明显边界」的亮斑轮廓，
    帮助区分边界清晰病灶与「黏在网上的」BIRADS 3 斑块。
    """
    def __init__(self, radius=2, percent=150):
        self.radius = radius
        self.percent = percent

    def __call__(self, img):
        return img.filter(ImageFilter.UnsharpMask(radius=self.radius, percent=self.percent))


def get_image_path(mammo_dir: str, image_id: str, extensions=(".png", ".jpg", ".jpeg")):
    """根据 image_id 在 Mammo 目录下查找图片路径（兼容大小写）。"""
    base = Path(mammo_dir)
    name_upper = image_id.upper()
    name_lower = image_id.lower()
    name_orig = image_id
    for ext in extensions:
        for name in (name_orig, name_upper, name_lower):
            p = base / f"{name}{ext}"
            if p.exists():
                return str(p)
    return None


def train_val_test_split(
    metadata_path: str,
    mammo_dir: str,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42,
):
    """
    按比例划分训练集 / 验证集 / 测试集，并过滤掉找不到图片的样本。
    使用分层划分（stratify），使 train/val/test 中 BIRADS 1–5 的比例尽量一致。
    保留 BIRADS 1–5，五分类标签 0/1/2/3/4 对应 1/2/3/4/5。
    返回: (train_df, val_df, test_df)，每份包含 image_id, path, label (0-4)
    """
    df = pd.read_csv(metadata_path)
    # B 列：假设为第二列，即 birads_general
    if "birads_general" in df.columns:
        score_col = "birads_general"
    else:
        score_col = df.columns[1]
    df = df.rename(columns={score_col: "birads"})
    df["birads"] = pd.to_numeric(df["birads"], errors="coerce")
    df = df.dropna(subset=["birads"])
    df["birads"] = df["birads"].astype(int)
    # 保留 BIRADS 1–5
    df = df[df["birads"].between(1, 5)]

    paths = []
    for iid in df["image_id"]:
        p = get_image_path(mammo_dir, str(iid))
        paths.append(p)
    df["path"] = paths
    df = df[df["path"].notna()].reset_index(drop=True)

    # 五分类：1->0, 2->1, 3->2, 4->3, 5->4
    df["label"] = (df["birads"] - 1).astype(np.int64)

    # 分层划分：先分出测试集，再从剩余中分出验证集，使各类别比例在 train/val/test 中一致
    train_val_df, test_df = train_test_split(
        df, test_size=test_ratio, stratify=df["label"], random_state=random_state,
    )
    val_ratio_second = val_ratio / (1 - test_ratio)  # 在 train_val 中验证集所占比例
    train_df, val_df = train_test_split(
        train_val_df, test_size=val_ratio_second, stratify=train_val_df["label"], random_state=random_state,
    )
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    return train_df, val_df, test_df


# 常用预处理：ResNet 通常 224x224，ImageNet 均值和方差
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_train_transform(image_size=224, stronger_aug=False, use_clahe=False, use_sharpen=False):
    """
    训练时变换。use_clahe/use_sharpen 针对乳腺影像：增强亮斑与网状对比、强化边界。
    """
    pre_list = []
    if use_clahe:
        pre_list.append(CLAHETransform(clip_limit=2.0, tile_size=8))
    if use_sharpen:
        pre_list.append(UnsharpMaskTransform(radius=2, percent=150))
    if stronger_aug:
        transform_list = pre_list + [
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
            transforms.RandomGrayscale(p=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    else:
        transform_list = pre_list + [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    return transforms.Compose(transform_list)


def get_eval_transform(image_size=224, use_clahe=False, use_sharpen=False):
    """验证/测试时与训练保持一致的预处理（CLAHE/锐化），无随机增强。"""
    pre_list = []
    if use_clahe:
        pre_list.append(CLAHETransform(clip_limit=2.0, tile_size=8))
    if use_sharpen:
        pre_list.append(UnsharpMaskTransform(radius=2, percent=150))
    transform_list = pre_list + [
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
    return transforms.Compose(transform_list)


class BIRADSDataset(Dataset):
    """BIRADS 数据集：每项为 (image_tensor, label)。"""

    def __init__(self, dataframe, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = row["path"]
        label = int(row["label"])
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


def create_dataloaders(
    metadata_path: str,
    mammo_dir: str,
    batch_size: int = 32,
    num_workers: int = 0,
    image_size: int = 224,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42,
    stronger_aug: bool = False,
    use_clahe: bool = False,
    use_sharpen: bool = False,
):
    """
    创建 train / val / test DataLoader。
    use_clahe/use_sharpen 与训练一致时，验证/测试也使用相同预处理。
    返回: train_loader, val_loader, test_loader, (train_df, val_df, test_df)
    """
    train_df, val_df, test_df = train_val_test_split(
        metadata_path, mammo_dir,
        val_ratio=val_ratio, test_ratio=test_ratio, random_state=random_state,
    )
    train_ds = BIRADSDataset(
        train_df,
        transform=get_train_transform(image_size, stronger_aug=stronger_aug, use_clahe=use_clahe, use_sharpen=use_sharpen),
    )
    eval_transform = get_eval_transform(image_size, use_clahe=use_clahe, use_sharpen=use_sharpen)
    val_ds = BIRADSDataset(val_df, transform=eval_transform)
    test_ds = BIRADSDataset(test_df, transform=eval_transform)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    return train_loader, val_loader, test_loader, (train_df, val_df, test_df)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", default="Metadata.csv")
    parser.add_argument("--mammo_cropped", default="Mammo")
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--test_ratio", type=float, default=0.15)
    args = parser.parse_args()
    base = Path(__file__).resolve().parent
    meta = str(base / args.metadata)
    mammo = str(base / args.mammo)
    train_df, val_df, test_df = train_val_test_split(
        meta, mammo, val_ratio=args.val_ratio, test_ratio=args.test_ratio,
    )
    print("Train:", len(train_df), "Val:", len(val_df), "Test:", len(test_df))
    print("Label distribution (train):", train_df["label"].value_counts().sort_index().to_dict())
