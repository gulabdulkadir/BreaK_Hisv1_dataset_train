import os
import copy
import time
import random
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    balanced_accuracy_score
)


def seed_everything(seed=83):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def prepare_resized_images(df, src_root, dst_root, size=(224, 224)):
    unique_files = df['Filename'].unique()
    for rel_path in tqdm(unique_files, desc="Görseller 224x224 kontrol ediliyor"):
        src_path = os.path.normpath(os.path.join(src_root, rel_path))
        dst_path = os.path.normpath(os.path.join(dst_root, rel_path))
        if not os.path.exists(dst_path):
            os.makedirs(os.path.dirname(dst_path), exist_ok=True)
            with Image.open(src_path) as img:
                img = img.convert('RGB').resize(size)
                img.save(dst_path)


def preload_images_to_ram(df, root_dir):
    cache = {}
    unique_files = df['Filename'].unique()
    for rel_path in tqdm(unique_files, desc="Görseller RAM'e yükleniyor"):
        full_path = os.path.join(root_dir, rel_path)
        with Image.open(full_path) as img:
            cache[full_path] = img.convert('RGB')
    return cache


class DeepWeedsDataset(Dataset):
    def __init__(self, df, root_dir, transform=None, image_cache=None):
        self.paths = [os.path.join(root_dir, p) for p in df['Filename'].tolist()]
        self.labels = df['Label'].tolist()
        self.transform = transform
        self.image_cache = image_cache

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        if self.image_cache is not None and path in self.image_cache:
            image = self.image_cache[path]
        else:
            with Image.open(path) as img:
                image = img.convert('RGB')

        if self.transform:
            image = self.transform(image)

        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return image, label


# ==========================================================
# YOLLAR VE HİPERPARAMETRELER
# ==========================================================
root_dir = r'C:\Users\abdul\Desktop\ysa-DeepWeeds\dataset\images'
resized_dir = r'C:\Users\abdul\Desktop\ysa-DeepWeeds\dataset\images_224'
csv_path = r'C:\Users\abdul\Desktop\ysa-DeepWeeds\dataset\labels\labels.csv'
split_csv_path = r'C:\Users\abdul\Desktop\ysa-DeepWeeds\dataset\labels\metadata.csv'
save_dir = r'C:\Users\abdul\Desktop\ysa-DeepWeeds\exp1_sgd_nomomentum_baseline'
os.makedirs(save_dir, exist_ok=True)

seed_everything(83)
BATCH_SIZE = 16
NUM_EPOCHS = 15
LEARNING_RATE = 1e-3  # Momentumsuz SGD için düşük transfer learning adımı

# Augmentation yok: Sadece Tensor dönüşümü ve ImageNet normalizasyonu
eval_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ==========================================================
# VERİ BÖLME (%80 TRAIN / %10 VAL / %10 TEST) VE ÖNBELLEKLEME
# ==========================================================
if os.path.exists(split_csv_path):
    dataframe = pd.read_csv(split_csv_path)
else:
    dataframe = pd.read_csv(csv_path)
    dataframe['grp'] = 'train'
    _, temp_idx = train_test_split(
        dataframe.index, test_size=0.20, stratify=dataframe['Label'], random_state=42
    )
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.50, stratify=dataframe.loc[temp_idx, 'Label'], random_state=42
    )
    dataframe.loc[val_idx, 'grp'] = 'val'
    dataframe.loc[test_idx, 'grp'] = 'test'
    dataframe.to_csv(split_csv_path, index=False)

prepare_resized_images(dataframe, root_dir, resized_dir, size=(224, 224))
image_cache = preload_images_to_ram(dataframe, resized_dir)

train_df = dataframe[dataframe['grp'] == 'train'].reset_index(drop=True)
val_df = dataframe[dataframe['grp'] == 'val'].reset_index(drop=True)
test_df = dataframe[dataframe['grp'] == 'test'].reset_index(drop=True)

train_dataset = DeepWeedsDataset(train_df, resized_dir, transform=eval_transform, image_cache=image_cache)
val_dataset = DeepWeedsDataset(val_df, resized_dir, transform=eval_transform, image_cache=image_cache)
test_dataset = DeepWeedsDataset(test_df, resized_dir, transform=eval_transform, image_cache=image_cache)

print(f'Train: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset)}')

train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)
val_dataloader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, pin_memory=True)
test_dataloader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, pin_memory=True)

label_to_name = (
    dataframe[['Label', 'Species']]
    .drop_duplicates()
    .sort_values('Label')
    .set_index('Label')['Species']
    .to_dict()
)
class_names = [label_to_name[i] for i in sorted(label_to_name.keys())]
num_classes = len(class_names)
print('Sınıf isimleri:', class_names)

# ==========================================================
# MODEL, OPTİMİZER (MOMENTUMSUZ SGD) VE LOSS
# ==========================================================
device = 'cuda' if torch.cuda.is_available() else 'cpu'
if device == 'cuda':
    torch.backends.cudnn.benchmark = True

model = models.efficientnet_b0(weights='DEFAULT')
in_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(in_features, num_classes)
model = model.to(device)

optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=0.0)
criterion = nn.CrossEntropyLoss()
scaler = torch.amp.GradScaler('cuda', enabled=(device == 'cuda'))

# ==========================================================
# EĞİTİM DÖNGÜSÜ
# ==========================================================
best_val_loss = float('inf')
best_val_acc = 0.0
best_model_wts = copy.deepcopy(model.state_dict())
start_time = time.time()

epoch_results = {}
history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}

for epoch in range(NUM_EPOCHS):
    epoch_start = time.time()
    for phase in ['train', 'val']:
        if phase == 'train':
            model.train()
            loader = train_dataloader
            dataset_len = len(train_dataset)
        else:
            model.eval()
            loader = val_dataloader
            dataset_len = len(val_dataset)

        progress_bar = tqdm(loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS} [{phase.upper()}]", leave=False)
        running_loss = 0.0
        running_corrects = 0

        for inputs, labels in progress_bar:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.set_grad_enabled(phase == 'train'):
                with torch.amp.autocast('cuda', enabled=(device == 'cuda')):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                if phase == 'train':
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()

            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)

        epoch_results[f'{phase}_loss'] = running_loss / dataset_len
        epoch_results[f'{phase}_acc'] = (running_corrects.double() / dataset_len).item()

    epoch_time = time.time() - epoch_start
    train_loss, train_acc = epoch_results['train_loss'], epoch_results['train_acc']
    val_loss, val_acc = epoch_results['val_loss'], epoch_results['val_acc']

    history['train_loss'].append(train_loss)
    history['val_loss'].append(val_loss)
    history['train_acc'].append(train_acc)
    history['val_acc'].append(val_acc)

    print("┌────────────────────────────────────────────────────────┐")
    print(f"│ EPOCH {epoch+1:02d}/{NUM_EPOCHS:02d} ÖZETİ ({epoch_time:.1f} saniye)")
    print("├────────────────────────────────────────────────────────┤")
    print(f"│ TRAIN -> Loss: {train_loss:.4f} | Acc: %{train_acc*100:.2f}")
    print(f"│ VAL   -> Loss: {val_loss:.4f} | Acc: %{val_acc*100:.2f}")
    print("└────────────────────────────────────────────────────────┘")

    if val_loss < best_val_loss:
        print(f"│ >>> YENİ EN İYİ MODEL! (Val Loss: {best_val_loss:.4f} -> {val_loss:.4f}) <<<")
        best_val_loss = val_loss
        best_val_acc = val_acc
        best_model_wts = copy.deepcopy(model.state_dict())
        torch.save(best_model_wts, os.path.join(save_dir, "best_efficientnet_b0.pth"))

total_time = time.time() - start_time
print(f"\nEğitim tamamlandı! Toplam süre: {total_time/60:.2f} dk | En iyi Val Loss: {best_val_loss:.4f} | En iyi Val Acc: %{best_val_acc*100:.2f}")

# ==========================================================
# 1. GRAFİK: TRAIN & VAL LOSS
# ==========================================================
epochs_range = range(1, NUM_EPOCHS + 1)

plt.figure(figsize=(10, 5))
plt.plot(epochs_range, history['train_loss'], label='Train Loss', marker='o')
plt.plot(epochs_range, history['val_loss'], label='Val Loss', marker='s')
plt.title('Train ve Validation Loss Değişimi (SGD - Momentumsuz Baseline)')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig(os.path.join(save_dir, 'train_val_loss.png'), dpi=300)
plt.show()

# ==========================================================
# 2. GRAFİK: TRAIN & VAL ACCURACY
# ==========================================================
plt.figure(figsize=(10, 5))
plt.plot(epochs_range, [a * 100 for a in history['train_acc']], label='Train Accuracy (%)', marker='o')
plt.plot(epochs_range, [a * 100 for a in history['val_acc']], label='Val Accuracy (%)', marker='s')
plt.title('Train ve Validation Accuracy Değişimi (SGD - Momentumsuz Baseline)')
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig(os.path.join(save_dir, 'train_val_accuracy.png'), dpi=300)
plt.show()

# ==========================================================
# 3. TEST DEĞERLENDİRMESİ VE CONFUSION MATRIX
# ==========================================================
model.load_state_dict(best_model_wts)
model.eval()

all_preds = []
all_labels = []
test_running_corrects = 0

with torch.no_grad(), torch.amp.autocast('cuda', enabled=(device == 'cuda')):
    for inputs, labels in tqdm(test_dataloader, desc="Test Değerlendirmesi"):
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)

        test_running_corrects += torch.sum(preds == labels.data)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

test_acc = (test_running_corrects.double() / len(test_dataset)).item()
bal_acc = balanced_accuracy_score(all_labels, all_preds)

print(f"\n>>> TEST ACCURACY (En İyi Model): %{test_acc*100:.2f} <<<")
print(f">>> TEST BALANCED ACCURACY:       %{bal_acc*100:.2f} <<<\n")
print("Sınıflandırma Raporu:")
print(classification_report(all_labels, all_preds, target_names=class_names, digits=4))

cm = confusion_matrix(all_labels, all_preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)

fig, ax = plt.subplots(figsize=(10, 8))
disp.plot(cmap='Blues', ax=ax, values_format='d', xticks_rotation=45)
plt.title(f'Test Confusion Matrix (Acc: %{test_acc*100:.2f} | Bal Acc: %{bal_acc*100:.2f})')
plt.tight_layout()
plt.savefig(os.path.join(save_dir, 'test_confusion_matrix.png'), dpi=300)
plt.show()