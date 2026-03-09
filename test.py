# -*- coding: utf-8 -*-
"""
BIRADS 五分类测试脚本：加载最佳模型，在测试集上评估并输出指标（类别 1–5）
"""
import argparse
from pathlib import Path
import torch
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from dataset import create_dataloaders
from train import build_model


@torch.no_grad()
def evaluate_test(model, test_loader, device):
    """在测试集上预测，返回真实标签与预测标签。"""
    model.eval()
    all_preds = []
    all_labels = []
    for images, labels in test_loader:
        images = images.to(device)
        logits = model(images)
        preds = logits.argmax(dim=1).cpu().numpy()
        all_preds.append(preds)
        all_labels.append(labels.numpy())
    return np.concatenate(all_preds), np.concatenate(all_labels)


def main():
    parser = argparse.ArgumentParser(description="BIRADS ResNet-50 测试")
    parser.add_argument("--metadata", default="Metadata.csv")
    parser.add_argument("--mammo", default="Mammo_Cropped")
    parser.add_argument("--checkpoint", default="checkpoints/best.pt", help="最佳模型权重路径")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--test_ratio", type=float, default=0.15)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = Path(__file__).resolve().parent
    meta = str(base / args.metadata)
    mammo = str(base / args.mammo)

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_absolute():
        ckpt_path = base / ckpt_path
    if not ckpt_path.exists():
        raise FileNotFoundError(f"未找到 checkpoint: {ckpt_path}，请先运行 train.py 训练模型。")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    # 与训练时一致的预处理与模型结构
    use_clahe = ckpt.get("use_clahe", False)
    use_sharpen = ckpt.get("use_sharpen", False)
    use_attention = ckpt.get("use_attention", True)
    num_classes = ckpt.get("num_classes", 5)

    _, _, test_loader, _ = create_dataloaders(
        meta, mammo,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=args.image_size,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        random_state=args.seed,
        use_clahe=use_clahe,
        use_sharpen=use_sharpen,
    )

    model = build_model(num_classes=num_classes, pretrained=False, use_attention=use_attention)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model = model.to(device)

    y_pred, y_true = evaluate_test(model, test_loader, device)
    acc = (y_pred == y_true).mean()
    print("=" * 60)
    print("BIRADS 五分类 — 测试集评估 (类别: 1, 2, 3, 4, 5)")
    print("=" * 60)
    print(f"测试样本数: {len(y_true)}")
    print(f"总体准确率: {acc*100:.2f}%")
    print()
    target_names = [f"BIRADS_{i+1}" for i in range(num_classes)]
    print("分类报告 (BIRADS 1–5):")
    print(classification_report(y_true, y_pred, target_names=target_names, digits=4, zero_division=0))
    print("混淆矩阵 (行=真实, 列=预测):")
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(num_classes))
    print(cm)
    print("=" * 60)


if __name__ == "__main__":
    main()
