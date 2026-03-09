# -*- coding: utf-8 -*-
"""
基于 ResNet-50 的 BIRADS 五分类训练脚本
"""
import os
import argparse
from pathlib import Path
import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights
from tqdm import tqdm

from dataset import create_dataloaders


class SEBlock(nn.Module):
    """
    通道注意力 (Squeeze-and-Excitation)：对 backbone 输出的 2048 维特征做通道重加权，
    让模型更关注与「亮斑/病灶/网状纹理」相关的通道，利于区分 BIRADS 1–5。
    """
    def __init__(self, channels, reduction=16):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        # x: (B, C)
        w = self.fc(x)
        return x * w


def build_model(num_classes=5, pretrained=True, dropout=0.3, use_attention=True):
    """
    构建 ResNet-50，分类头为 [SE 可选] + Dropout + 全连接。
    use_attention=True 时在 fc 前加入 SE 通道注意力，突出病灶相关特征。
    """
    if pretrained:
        weights = ResNet50_Weights.IMAGENET1K_V2
        model = resnet50(weights=weights)
    else:
        model = resnet50(weights=None)
    in_features = model.fc.in_features
    if use_attention:
        head = nn.Sequential(
            SEBlock(in_features, reduction=16),
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
    else:
        head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
    model.fc = head
    return model


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    pbar = tqdm(loader, desc="Train", leave=False)
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        pred = logits.argmax(dim=1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
        pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{100*correct/total:.2f}%")
    return total_loss / len(loader), correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)
        total_loss += loss.item()
        pred = logits.argmax(dim=1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
    return total_loss / len(loader), correct / total


def main():
    parser = argparse.ArgumentParser(description="BIRADS ResNet-50 训练")
    parser.add_argument("--metadata", default="Metadata.csv", help="元数据 CSV 路径")
    parser.add_argument("--mammo", default="Mammo_Cropped", help="乳腺影像目录")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--test_ratio", type=float, default=0.15)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--save_dir", default="checkpoints", help="模型与日志保存目录")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dropout", type=float, default=0.3, help="分类头 Dropout 比例，减轻过拟合")
    parser.add_argument("--label_smoothing", type=float, default=0.1, help="标签平滑 (0 表示关闭)")
    parser.add_argument("--freeze_epochs", type=int, default=0, help="前 N 个 epoch 只训练分类头，0 表示不冻结")
    parser.add_argument("--freeze_layer12", action="store_true", help="冻结 layer1 和 layer2，只训练 layer3/4 与分类头")
    parser.add_argument("--weight_decay", type=float, default=1e-3, help="权重衰减，越大正则越强")
    parser.add_argument("--stronger_aug", action="store_true", help="使用更强数据增强 (RandomResizedCrop 等)")
    parser.add_argument("--no_clahe", action="store_true", help="关闭 CLAHE 预处理（默认开启）")
    parser.add_argument("--no_sharpen", action="store_true", help="关闭锐化预处理（认开启）")
    parser.add_argument("--no_attention", action="store_true", help="关闭 SE 注意力")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    base = Path(__file__).resolve().parent
    meta = str(base / args.metadata)
    mammo = str(base / args.mammo)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, test_loader, _ = create_dataloaders(
        meta, mammo,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=args.image_size,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        random_state=args.seed,
        stronger_aug=args.stronger_aug,
        use_clahe=not args.no_clahe,
        use_sharpen=not args.no_sharpen,
    )

    num_classes = 5  # BIRADS 1–5
    model = build_model(
        num_classes=num_classes, pretrained=True, dropout=args.dropout,
        use_attention=not args.no_attention,
    ).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # 可选：冻结 layer1 和 layer2，只训练 layer3/4 与分类头
    if args.freeze_layer12:
        for name, param in model.named_parameters():
            if name.startswith("layer1.") or name.startswith("layer2."):
                param.requires_grad = False
        print("冻结 layer1 和 layer2，训练 layer3/4 与分类头")
    # 可选：前若干 epoch 只训练分类头，减轻早期过拟合
    elif args.freeze_epochs > 0:
        for name, param in model.named_parameters():
            if "fc" not in name:
                param.requires_grad = False
        print(f"前 {args.freeze_epochs} 个 epoch 冻结 backbone，仅训练分类头")

    best_val_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        if args.freeze_epochs > 0 and not args.freeze_layer12 and epoch == args.freeze_epochs + 1:
            for param in model.parameters():
                param.requires_grad = True
            print("解冻 backbone，开始全网络微调")
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        print(f"Epoch {epoch}/{args.epochs} | Train Loss: {train_loss:.4f} Acc: {train_acc*100:.2f}% | Val Loss: {val_loss:.4f} Acc: {val_acc*100:.2f}%")
        ckpt = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_acc": val_acc,
            "num_classes": num_classes,
            "use_attention": not args.no_attention,
            "use_clahe": not args.no_clahe,
            "use_sharpen": not args.no_sharpen,
        }
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(ckpt, save_dir / "best.pt")
            print(f"  -> 保存最佳模型 (val_acc={val_acc*100:.2f}%)")
        if epoch % 5 == 0:
            torch.save(ckpt, save_dir / f"epoch_{epoch}.pt")
            print(f"  -> 每 5 轮保存: epoch_{epoch}.pt")
    print("训练完成，最佳验证准确率:", f"{best_val_acc*100:.2f}%")


if __name__ == "__main__":
    main()
