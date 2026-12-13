import os
import torch
import torch.nn as nn
import cv2
import glob
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from patchify import patchify
import albumentations as A
from albumentations.augmentations.dropout.coarse_dropout import CoarseDropout as Cutout
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset, DataLoader, random_split
from torchmetrics.classification import MulticlassAccuracy, MulticlassJaccardIndex, MulticlassF1Score, ConfusionMatrix
from tqdm import tqdm

# ==== Class Mappings ====
BGR_classes = {
    'Water': [41, 169, 226],
    'Land': [246, 41, 132],
    'Road': [228, 193, 110],
    'Building': [152, 16, 60],
    'Vegetation': [58, 221, 254],
    'Unlabeled': [155, 155, 155]
}
color2label = {tuple(v): i for i, (k, v) in enumerate(BGR_classes.items())}
VALID_CLASSES = [0, 1, 2, 3, 4]  # Exclude Unlabeled (5)


def preprocess_mask(mask):
    h, w, _ = mask.shape
    cls_mask = np.zeros((h, w), dtype=np.uint8) + 255
    for color, idx in color2label.items():
        cls_mask[np.all(mask == color, axis=-1)] = idx
    return cls_mask


class SatelliteDataset(Dataset):
    def __init__(self, root):
        self.root = root
        self.img_paths = []
        for tile_folder in sorted(glob.glob(os.path.join(root, 'Tile*'))):
            images = sorted(glob.glob(os.path.join(tile_folder, 'images', '*.jpg')))
            self.img_paths.extend(images)

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        mask_path = img_path.replace('images', 'masks').replace('.jpg', '.png')
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(mask_path)
        cls_mask = preprocess_mask(mask)
        return image, cls_mask


def pad_to_patch_size(image, patch_size):
    h, w = image.shape[:2]
    pad_h = (patch_size - h % patch_size) % patch_size
    pad_w = (patch_size - w % patch_size) % patch_size
    return cv2.copyMakeBorder(image, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0)


class SatellitePatchesDataset(Dataset):
    def __init__(self, patches_images, patches_masks, transform=None):
        self.patches_images = patches_images
        self.patches_masks = patches_masks
        self.transform = transform

    def __len__(self):
        return len(self.patches_images)

    def __getitem__(self, idx):
        patch_image = self.patches_images[idx]
        patch_mask = self.patches_masks[idx]
        if self.transform:
            transformed = self.transform(image=patch_image, mask=patch_mask)
            patch_image = transformed["image"]
            patch_mask = transformed["mask"]
        patch_mask[patch_mask == 5] = 255
        return patch_image, patch_mask.long()


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class UNet(nn.Module):
    def __init__(self, in_channels=3, num_classes=6):
        super().__init__()
        self.dconv_down1 = DoubleConv(in_channels, 64)
        self.dconv_down2 = DoubleConv(64, 128)
        self.dconv_down3 = DoubleConv(128, 256)
        self.dconv_down4 = DoubleConv(256, 512)
        self.maxpool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(512, 1024)
        self.up_transpose4 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.dconv_up4 = DoubleConv(1024, 512)
        self.up_transpose3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dconv_up3 = DoubleConv(512, 256)
        self.up_transpose2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dconv_up2 = DoubleConv(256, 128)
        self.up_transpose1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dconv_up1 = DoubleConv(128, 64)
        self.conv_last = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x):
        x1 = self.dconv_down1(x)
        x2 = self.maxpool(x1)
        x3 = self.dconv_down2(x2)
        x4 = self.maxpool(x3)
        x5 = self.dconv_down3(x4)
        x6 = self.maxpool(x5)
        x7 = self.dconv_down4(x6)
        x8 = self.maxpool(x7)
        x9 = self.bottleneck(x8)
        x = self.up_transpose4(x9)
        x = torch.cat([x, x7], dim=1)
        x = self.dconv_up4(x)
        x = self.up_transpose3(x)
        x = torch.cat([x, x5], dim=1)
        x = self.dconv_up3(x)
        x = self.up_transpose2(x)
        x = torch.cat([x, x3], dim=1)
        x = self.dconv_up2(x)
        x = self.up_transpose1(x)
        x = torch.cat([x, x1], dim=1)
        x = self.dconv_up1(x)
        return self.conv_last(x)


def create_dataloaders(dataset, batch_size, num_workers=0, train=True):
    return DataLoader(dataset, batch_size=batch_size, shuffle=train, num_workers=num_workers, pin_memory=True)


def train_one_epoch(model, dataloader, optimizer, loss_fn, device, metrics, confmat=None):
    model.train()
    running_loss = 0
    for images, masks in tqdm(dataloader):
        images, masks = images.to(device), masks.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = loss_fn(outputs, masks)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        preds = torch.argmax(outputs, dim=1)
        for metric in metrics.values():
            metric.update(preds[masks != 255], masks[masks != 255])
        if confmat:
            confmat.update(preds[masks != 255], masks[masks != 255])
    avg_loss = running_loss / len(dataloader)
    metric_scores = {name: metric.compute().item() for name, metric in metrics.items()}
    for metric in metrics.values():
        metric.reset()
    return avg_loss, metric_scores


def validate(model, dataloader, loss_fn, device, metrics, confmat=None):
    model.eval()
    running_loss = 0
    with torch.no_grad():
        for images, masks in tqdm(dataloader):
            images, masks = images.to(device), masks.to(device)
            outputs = model(images)
            loss = loss_fn(outputs, masks)
            running_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            for metric in metrics.values():
                metric.update(preds[masks != 255], masks[masks != 255])
            if confmat:
                confmat.update(preds[masks != 255], masks[masks != 255])
    avg_loss = running_loss / len(dataloader)
    metric_scores = {name: metric.compute().item() for name, metric in metrics.items()}
    for metric in metrics.values():
        metric.reset()
    return avg_loss, metric_scores


if __name__ == "__main__":
    class Config:
        DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        NUM_CLASSES = 6
        IN_CHANNELS = 3
        NUM_EPOCHS = 100
        BATCH_SIZE = 8
        LEARNING_RATE = 0.001
        class_weights = [1.2777, 0.3118, 1.7162, 1.2661, 1.6433, 0.0]
        MODEL_SAVE_FOLDER = 'saved_models'
        MODEL_NAME = 'unet_model.pth'
        OPTIMIZER = torch.optim.Adam
        METRICS = {
            'accuracy': MulticlassAccuracy(num_classes=NUM_CLASSES, ignore_index=5).to(DEVICE),
            'dice': MulticlassF1Score(num_classes=NUM_CLASSES, average='macro', ignore_index=5).to(DEVICE),
            'jaccard': MulticlassJaccardIndex(num_classes=NUM_CLASSES, average='macro', ignore_index=5).to(DEVICE),
        }

    config = Config()
    device = config.DEVICE
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(config.class_weights, dtype=torch.float, device=device), ignore_index=255)
    os.makedirs(config.MODEL_SAVE_FOLDER, exist_ok=True)

    root = r"E:\\Orkida Gjeli\\Diploma\\Diploma\\pythonProject7\\Dataset\\DubaiDataset"
    patch_size = 256

    base_dataset = SatelliteDataset(root=root)
    print(f"Found {len(base_dataset)} full images")

    image_patches, mask_patches = [], []
    for image, mask in base_dataset:
        image = pad_to_patch_size(image, patch_size)
        mask = pad_to_patch_size(mask, patch_size)
        img_p = patchify(image, (patch_size, patch_size, 3), step=patch_size)
        mask_p = patchify(mask, (patch_size, patch_size), step=patch_size)
        for i in range(img_p.shape[0]):
            for j in range(img_p.shape[1]):
                image_patches.append(img_p[i, j, 0])
                mask_patches.append(mask_p[i, j])

    transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        Cutout(num_holes=8, max_h_size=32, max_w_size=32, fill_value=0, p=0.3),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])

    patches_dataset = SatellitePatchesDataset(image_patches, mask_patches, transform=transform)
    train_size = int(0.8 * len(patches_dataset))
    val_size = len(patches_dataset) - train_size
    train_dataset, val_dataset = random_split(patches_dataset, [train_size, val_size])

    train_loader = create_dataloaders(train_dataset, config.BATCH_SIZE, num_workers=2, train=True)
    val_loader = create_dataloaders(val_dataset, config.BATCH_SIZE, num_workers=2, train=False)

    model = UNet(in_channels=config.IN_CHANNELS, num_classes=config.NUM_CLASSES).to(device)
    optimizer = config.OPTIMIZER(model.parameters(), lr=config.LEARNING_RATE)
    metrics = config.METRICS
    best_val_loss = float('inf')

    confmat_train = ConfusionMatrix(task='multiclass', num_classes=config.NUM_CLASSES, ignore_index=255).to(device)
    confmat_val = ConfusionMatrix(task='multiclass', num_classes=config.NUM_CLASSES, ignore_index=255).to(device)

    for epoch in range(1, config.NUM_EPOCHS + 1):
        print(f"Epoch {epoch}/{config.NUM_EPOCHS}")
        is_last_epoch = (epoch == config.NUM_EPOCHS)
        train_loss, train_metrics = train_one_epoch(model, train_loader, optimizer, loss_fn, device, metrics, confmat=confmat_train if is_last_epoch else None)
        val_loss, val_metrics = validate(model, val_loader, loss_fn, device, metrics, confmat=confmat_val if is_last_epoch else None)

        print(f"Train Loss: {train_loss:.4f} - Val Loss: {val_loss:.4f}")
        for metric_name in metrics.keys():
            print(f"{metric_name.capitalize()} - Train: {train_metrics[metric_name]:.4f} Val: {val_metrics[metric_name]:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), os.path.join(config.MODEL_SAVE_FOLDER, config.MODEL_NAME))
            print("Model saved.")

    # Plot confusion matrices after last epoch
    class_names = list(BGR_classes.keys())
    train_cm = confmat_train.compute().cpu().numpy()
    val_cm = confmat_val.compute().cpu().numpy()

    plt.figure(figsize=(10, 8))
    sns.heatmap(train_cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title("Confusion Matrix - Train")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 8))
    sns.heatmap(val_cm, annot=True, fmt='d', cmap='Greens', xticklabels=class_names, yticklabels=class_names)
    plt.title("Confusion Matrix - Validation")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.show()
