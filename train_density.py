# -*- coding: utf-8 -*-
"""
乳房密度 A/B/C/D 四分类训练脚本（与 BIRADS 程序结构一致）
标签来自 Metadata C 列 (acr_class)，模型为 ResNet-50 + SE + 分类头。
支持 Mixup：B/C 级间存在强连续性，线性混合不同等级图像可提升边界案例判别力。
"""
import argparse
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.beta import Beta
from tqdm import tqdm

from dataset_density import create_dataloaders
from train import build_model, train_one_epoch, evaluate


def mixup_data_bc_only(x, y, alpha=0.2):
    """
    Mixup 仅对 B(1)、C(2) 样本：将 B 与 C 配对线性混合，A(0)、D(3) 不参与混合。
    B/C 级间连续性强，混合可提升边界案例判别力。
    """
    if alpha <= 0:
        return x, y, y, torch.ones(x.size(0), device=x.device)
    batch_size = x.size(0)
    device = x.device
    mixed_x = x.clone()
    y_a = y.clone()
    y_b = y.clone()
    lam_arr = torch.ones(batch_size, device=device)

    bc_mask = (y == 1) | (y == 2)
    bc_indices = bc_mask.nonzero(as_tuple=True)[0]
    bc_indices = bc_indices[torch.randperm(bc_indices.size(0), device=device)]
    n_bc = bc_indices.size(0)
    for k in range(0, n_bc - 1, 2):
        i, j = bc_indices[k].item(), bc_indices[k + 1].item()
        lam = Beta(alpha, alpha).sample().item()
        mixed_x[i] = lam * x[i] + (1 - lam) * x[j]
        y_a[i], y_b[i], lam_arr[i] = y[i], y[j], lam
    return mixed_x, y_a, y_b, lam_arr


def mixup_criterion_per_sample(criterion, pred, y_a, y_b, lam_arr):
    """逐样本 Mixup 损失：lam_i * CE(pred_i, y_a_i) + (1-lam_i) * CE(pred_i, y_b_i)。"""
    label_smoothing = getattr(criterion, "label_smoothing", 0.0)
    loss_a = F.cross_entropy(pred, y_a, reduction="none", label_smoothing=label_smoothing)
    loss_b = F.cross_entropy(pred, y_b, reduction="none", label_smoothing=label_smoothing)
    return (lam_arr * loss_a + (1 - lam_arr) * loss_b).mean()


def train_one_epoch_mixup(model, loader, criterion, optimizer, device, mixup_alpha=0.2):
    """带 Mixup 的训练一轮（仅 B/C 混合）。"""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    pbar = tqdm(loader, desc="Train", leave=False)
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        mixed_x, y_a, y_b, lam_arr = mixup_data_bc_only(images, labels, mixup_alpha)
        optimizer.zero_grad()
        logits = model(mixed_x)
        loss = mixup_criterion_per_sample(criterion, logits, y_a, y_b, lam_arr)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        pred = logits.argmax(dim=1)
        correct += (lam_arr * (pred == y_a).float() + (1 - lam_arr) * (pred == y_b).float()).sum().item()
        total += labels.size(0)
        pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{100*correct/total:.2f}%")
    return total_loss / len(loader), correct / total


def main():
    parser = argparse.ArgumentParser(description="乳房密度 A/B/C/D 四分类 ResNet-50 训练")
    parser.add_argument("--metadata", default="Metadata.csv", help="元数据 CSV 路径")
    parser.add_argument("--mammo", default="Mammo_Cropped", help="乳腺影像目录")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--test_ratio", type=float, default=0.15)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--save_dir", default="checkpoints_density", help="模型保存目录")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--label_smoothing", type=float, default=0.1)
    parser.add_argument("--freeze_epochs", type=int, default=0)
    parser.add_argument("--freeze_layer12", action="store_true")
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--stronger_aug", action="store_true")
    parser.add_argument("--no_clahe", action="store_true")
    parser.add_argument("--no_sharpen", action="store_true")
    parser.add_argument("--no_attention", action="store_true")
    parser.add_argument("--mixup_alpha", type=float, default=0.2, help="Mixup 强度（仅 B/C 混合），0 表示关闭，建议 0.2–0.4")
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

    num_classes = 4  # 乳房密度 A / B / C / D
    model = build_model(
        num_classes=num_classes, pretrained=True, dropout=args.dropout,
        use_attention=not args.no_attention,
    ).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    if args.freeze_layer12:
        for name, param in model.named_parameters():
            if name.startswith("layer1.") or name.startswith("layer2."):
                param.requires_grad = False
        print("冻结 layer1 和 layer2，训练 layer3/4 与分类头")
    elif args.freeze_epochs > 0:
        for name, param in model.named_parameters():
            if "fc" not in name:
                param.requires_grad = False
        print(f"前 {args.freeze_epochs} 个 epoch 冻结 backbone，仅训练分类头")

    if args.mixup_alpha > 0:
        print(f"启用 Mixup (alpha={args.mixup_alpha})，仅对 B/C 样本混合，增强边界案例判别力")

    best_val_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        if args.freeze_epochs > 0 and not args.freeze_layer12 and epoch == args.freeze_epochs + 1:
            for param in model.parameters():
                param.requires_grad = True
            print("解冻 backbone，开始全网络微调")
        if args.mixup_alpha > 0:
            train_loss, train_acc = train_one_epoch_mixup(
                model, train_loader, criterion, optimizer, device, mixup_alpha=args.mixup_alpha,
            )
        else:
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
            "mixup_alpha": args.mixup_alpha,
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
