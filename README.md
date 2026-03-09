# BIRADS 五分类 (ResNet-50)

基于 ResNet-50 的乳腺影像 **BIRADS 五分类**项目：BIRADS 1–5。标签来自 `Metadata.csv` 的 B 列（`birads_general`），图片存放在 `Mammo` 目录。

---

## 环境

```bash
pip install -r requirements.txt
```

依赖见 `requirements.txt`（含 PyTorch、torchvision、pandas、Pillow、scikit-learn、tqdm、opencv-python 等）。

---

## 项目结构

```
ResNet/
├── Metadata.csv      # 元数据，含 image_id 与 BIRADS 得分列
├── Mammo/            # 乳腺影像目录，文件名与 image_id 对应
├── dataset.py        # 数据加载、划分、预处理与 DataLoader
├── train.py          # ResNet-50 训练脚本
├── test.py           # 测试集评估脚本
├── requirements.txt
└── checkpoints/      # 训练生成的模型保存目录（默认）
```

---

## 数据

- **Metadata.csv**：至少包含 `image_id` 与 BIRADS 得分列（如 `birads_general`，取值 1–5）。代码**保留 BIRADS 1–5**；标签映射为 0/1/2/3/4 对应 1/2/3/4/5。划分采用分层采样，使 train/val/test 中各类比例一致。
- **Mammo/**：影像文件，命名与 `image_id` 对应（如 `Img001` 对应 `IMG001.png`），脚本会做大小写匹配。
- **划分**：默认按 70% / 15% / 15% 随机划分训练 / 验证 / 测试集（`--val_ratio`、`--test_ratio` 可调）。

---

## 预处理（dataset.py）

- **Resize**：统一缩放到 `image_size`（默认 224×224），ImageNet 均值/方差归一化。
- **训练增强**：随机水平/垂直翻转、旋转、ColorJitter；可选 `--stronger_aug` 使用 RandomResizedCrop 等更强增强。
- **可选**（需在训练时显式开启）：
  - **CLAHE**（默认开启，`--no_clahe` 关闭）：限制对比度自适应直方图均衡，增强亮斑与网状对比。
  - **锐化**（默认开启，`--no_sharpen` 关闭）：非锐化掩膜，强化病灶边界。

---

## 模型（train.py）

- **Backbone**：ResNet-50，ImageNet 预训练（IMAGENET1K_V2）。
- **分类头**：默认在全局池化后接 **SE 通道注意力** + **Dropout** + **全连接**（输出 `num_classes` 维）。可用 `--no_attention` 关闭 SE。

---

## 训练

```bash
python train.py --metadata Metadata.csv --mammo Mammo
```

**常用参数：**

| 参数 | 默认 | 说明 |
|------|------|------|
| `--batch_size` | 32 | 批大小 |
| `--epochs` | 40 | 训练轮数 |
| `--lr` | 1e-4 | 学习率 |
| `--image_size` | 224 | 输入边长 |
| `--val_ratio` / `--test_ratio` | 0.15 | 验证/测试集比例 |
| `--save_dir` | checkpoints | 模型保存目录 |
| `--dropout` | 0.3 | 分类头 Dropout |
| `--label_smoothing` | 0.1 | 标签平滑 |
| `--weight_decay` | 1e-3 | 权重衰减 |
| `--freeze_epochs` | 0 | 前 N 轮只训练分类头，0 表示不冻结 |
| `--stronger_aug` | 关 | 更强数据增强 |
| `--clahe` | 关 | 启用 CLAHE 预处理 |
| `--sharpen` | 关 | 启用锐化预处理 |
| `--no_attention` | 关 | 关闭 SE 通道注意力 |

**保存：** 验证准确率创新高时覆盖保存 `checkpoints/best.pt`。若代码中启用了“每 5 轮保存”，还会生成 `epoch_5.pt`、`epoch_10.pt` 等。

---

## 测试

```bash
python test.py --checkpoint checkpoints/best.pt
```

- 会从 checkpoint 中读取训练时使用的配置（`num_classes`、`use_attention`、`use_clahe`、`use_sharpen`），保证与训练时一致的预处理和模型结构。
- 输出：测试集总体准确率、各类别精确率/召回率/F1、混淆矩阵（`zero_division=0`，避免某类无预测时的告警）。

**参数：** `--metadata`、`--mammo`、`--checkpoint`、`--batch_size`、`--image_size`、`--val_ratio`、`--test_ratio`、`--num_workers`、`--seed` 等，需与训练时的划分一致（相同 `seed`、`val_ratio`、`test_ratio`）。

---

## 仅检查数据划分与标签分布

```bash
python dataset.py --metadata Metadata.csv --mammo Mammo
```

会打印训练/验证/测试样本数及训练集标签分布（五分类：0=BIRADS 1，1=2，2=3，3=4，4=5）。
