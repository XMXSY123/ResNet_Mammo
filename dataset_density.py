# -*- coding: utf-8 -*-
"""
乳房密度四分类数据集：Metadata C 列 (acr_class) 为 A/B/C/D，图片在 Mammo 目录
与 BIRADS 程序结构一致，复用 dataset 的预处理与划分逻辑。
"""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader

from dataset import get_image_path, get_train_transform, get_eval_transform


def train_val_test_split_density(
    metadata_path: str,
    mammo_dir: str,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42,
):
    """
    按比例划分训练/验证/测试集，标签来自 Metadata C 列 (acr_class)。
    保留 A、B、C、D 四类密度，四分类标签 0/1/2/3 对应 A/B/C/D。
    返回: (train_df, val_df, test_df)，每份包含 image_id, path, label (0-3)
    """
    df = pd.read_csv(metadata_path)
    if "acr_class" in df.columns:
        col = "acr_class"
    else:
        col = df.columns[2]  # C 列
    df = df.rename(columns={col: "density"})
    df["density"] = df["density"].astype(str).str.strip().str.upper()
    df = df[df["density"].isin(["A", "B", "C", "D"])]

    paths = []
    for iid in df["image_id"]:
        p = get_image_path(mammo_dir, str(iid))
        paths.append(p)
    df["path"] = paths
    df = df[df["path"].notna()].reset_index(drop=True)

    # 四分类：A->0, B->1, C->2, D->3
    df["label"] = df["density"].map({"A": 0, "B": 1, "C": 2, "D": 3}).astype(np.int64)

    train_val_df, test_df = train_test_split(
        df, test_size=test_ratio, stratify=df["label"], random_state=random_state,
    )
    val_ratio_second = val_ratio / (1 - test_ratio)
    train_df, val_df = train_test_split(
        train_val_df, test_size=val_ratio_second, stratify=train_val_df["label"], random_state=random_state,
    )
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    return train_df, val_df, test_df


class DensityDataset(Dataset):
    """乳房密度数据集：每项为 (image_tensor, label)，label 0/1/2/3 对应 A/B/C/D。"""

    def __init__(self, dataframe, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        from PIL import Image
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
    创建密度任务的 train / val / test DataLoader。
    返回: train_loader, val_loader, test_loader, (train_df, val_df, test_df)
    """
    train_df, val_df, test_df = train_val_test_split_density(
        metadata_path, mammo_dir,
        val_ratio=val_ratio, test_ratio=test_ratio, random_state=random_state,
    )
    train_ds = DensityDataset(
        train_df,
        transform=get_train_transform(image_size, stronger_aug=stronger_aug, use_clahe=use_clahe, use_sharpen=use_sharpen),
    )
    eval_transform = get_eval_transform(image_size, use_clahe=use_clahe, use_sharpen=use_sharpen)
    val_ds = DensityDataset(val_df, transform=eval_transform)
    test_ds = DensityDataset(test_df, transform=eval_transform)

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
    parser.add_argument("--mammo", default="Mammo_Cropped")
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--test_ratio", type=float, default=0.15)
    args = parser.parse_args()
    base = Path(__file__).resolve().parent
    meta = str(base / args.metadata)
    mammo = str(base / args.mammo)
    train_df, val_df, test_df = train_val_test_split_density(
        meta, mammo, val_ratio=args.val_ratio, test_ratio=args.test_ratio,
    )
    print("Density (A/B/C/D) — Train:", len(train_df), "Val:", len(val_df), "Test:", len(test_df))
    print("Label distribution (train):", train_df["label"].value_counts().sort_index().to_dict())
