import os
import copy
import torch
import pandas as pd
import numpy as np
import random
import torch.nn as nn
import time
import torch.optim as optim
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import models, transforms
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report


def seed_everything(seed=83):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class RandomRightAngleRotation:
    def __call__(self, img):
        angle = random.choice([0, 90, 180, 270])
        return img.rotate(angle) if angle != 0 else img


def prepare_resized_images(df, src_root, dst_root, size=(224, 224)):
    unique_files = df['filename'].unique()
    for rel_path in tqdm(unique_files, desc="Görseller 224x224 boyutlandırılıyor"):
        src_path = os.path.normpath(os.path.join(src_root, rel_path))
        dst_path = os.path.normpath(os.path.join(dst_root, rel_path))
        if not os.path.exists(dst_path):
            os.makedirs(os.path.dirname(dst_path), exist_ok=True)
            with Image.open(src_path) as img:
                img = img.convert('RGB').resize(size)
                img.save(dst_path)


class breakhis_v1(Dataset):
    def __init__(self, df, root_dir, transform=None):
        self.paths = [os.path.join(root_dir, p) for p in df['filename'].tolist()]
        self.labels = df['label'].tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        with Image.open(self.paths[idx]) as img:
            image = img.convert('RGB')

        if self.transform:
            image = self.transform(image)

        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return image, label


root_dir = r'C:\Users\abdul\Desktop\melanoma_skin_cancer_ysa\dataset\BreaKHis_v1'
resized_dir = r'C:\Users\abdul\Desktop\melanoma_skin_cancer_ysa\dataset\BreaKHis_224'
csv_path = r'C:\Users\abdul\Desktop\melanoma_skin_cancer_ysa\dataset\metadata.csv'
save_dir = r'C:\Users\abdul\Desktop\melanoma_skin_cancer_ysa\augmenteli'
os.makedirs(save_dir, exist_ok=True)

seed_everything(83)
BATCH_SIZE = 64

transform = {
    'train': transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        RandomRightAngleRotation(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ]),
    'eval': transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
}

dataframe = pd.read_csv(csv_path)
prepare_resized_images(dataframe, root_dir, resized_dir, size=(224, 224))

train_df = dataframe[dataframe['grp'] == 'train']
val_df = dataframe[dataframe['grp'] == 'val']
test_df = dataframe[dataframe['grp'] == 'test']

target_count = 4500

train_benign = train_df[train_df['label'] == 0]
train_malignant = train_df[train_df['label'] == 1]

train_benign_bal = pd.concat([
    train_benign,
    train_benign.sample(n=target_count - len(train_benign), replace=True, random_state=83)
])

train_malignant_bal = pd.concat([
    train_malignant,
    train_malignant.sample(n=target_count - len(train_malignant), replace=True, random_state=83)
])

train_df = pd.concat([train_benign_bal, train_malignant_bal], ignore_index=True)

train_dataset = breakhis_v1(df=train_df, root_dir=resized_dir, transform=transform['train'])
val_dataset = breakhis_v1(df=val_df, root_dir=resized_dir, transform=transform['eval'])
test_dataset = breakhis_v1(df=test_df, root_dir=resized_dir, transform=transform['eval'])

print(f'Train: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset)}')

train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)
val_dataloader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, pin_memory=True)
test_dataloader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, pin_memory=True)

id2label = {
    '0': 'benign',
    '1': 'malignant'
}

class_names = [id2label[i] for i in sorted(id2label.keys(), key=int)]
len_class = len(class_names)
print('Sınıf isimleri: ', class_names)

device = 'cuda' if torch.cuda.is_available() else 'cpu'

model = models.efficientnet_b0(weights='DEFAULT')
in_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(in_features, len_class)

model = model.to(device)

optimizer = optim.AdamW(model.parameters(), lr=0.0001, weight_decay=1e-4)
criterion = nn.CrossEntropyLoss()

num_epochs = 15
best_val_loss = float('inf')
best_val_acc = 0.0
best_model_wts = copy.deepcopy(model.state_dict())
start_time = time.time()

epoch_results = {}
history = {
    'train_loss': [],
    'val_loss': [],
    'train_acc': [],
    'val_acc': []
}

for epoch in range(num_epochs):
    epoch_start = time.time()
    for phase in ['train', 'val']:
        if phase == 'train':
            model.train()
            progress_bar = tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{num_epochs} [{phase.upper()}]", leave=False)
        else:
            model.eval()
            progress_bar = tqdm(val_dataloader, desc=f"Epoch {epoch+1}/{num_epochs} [{phase.upper()}]", leave=False)

        running_loss = 0.0
        running_corrects = 0

        for inputs, labels in progress_bar:
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            with torch.set_grad_enabled(phase == 'train'):
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)

                if phase == 'train':
                    loss.backward()
                    optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)

        if phase == 'train':
            len_train = len(train_dataset)
            epoch_loss = running_loss / len_train
            epoch_acc = (running_corrects.double() / len_train).item()
        else:
            len_val = len(val_dataset)
            epoch_loss = running_loss / len_val
            epoch_acc = (running_corrects.double() / len_val).item()
        epoch_results[f'{phase}_loss'] = epoch_loss
        epoch_results[f'{phase}_acc'] = epoch_acc

    epoch_time = time.time() - epoch_start
    train_loss, train_acc = epoch_results['train_loss'], epoch_results['train_acc']
    val_loss, val_acc = epoch_results['val_loss'], epoch_results['val_acc']

    history['train_loss'].append(train_loss)
    history['val_loss'].append(val_loss)
    history['train_acc'].append(train_acc)
    history['val_acc'].append(val_acc)

    print("┌────────────────────────────────────────────────────────┐")
    print(f"│ EPOCH {epoch+1:02d}/{num_epochs:02d} ÖZETİ ({epoch_time:.1f} saniye)")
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
epochs_range = range(1, num_epochs + 1)

plt.figure(figsize=(10, 5))
plt.plot(epochs_range, history['train_loss'], label='Train Loss', marker='o')
plt.plot(epochs_range, history['val_loss'], label='Val Loss', marker='s')
plt.title('Train ve Validation Loss Değişimi')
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
plt.title('Train ve Validation Accuracy Değişimi')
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

with torch.no_grad():
    for inputs, labels in tqdm(test_dataloader, desc="Test Değerlendirmesi"):
        inputs = inputs.to(device)
        labels = labels.to(device)

        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)

        test_running_corrects += torch.sum(preds == labels.data)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

test_acc = (test_running_corrects.double() / len(test_dataset)).item()
print(f"\n>>> TEST ACCURACY (En İyi Model): %{test_acc*100:.2f} <<<\n")
print("Sınıflandırma Raporu:")
print(classification_report(all_labels, all_preds, target_names=class_names, digits=4))

cm = confusion_matrix(all_labels, all_preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)

fig, ax = plt.subplots(figsize=(6, 6))
disp.plot(cmap='Blues', ax=ax, values_format='d')
plt.title(f'Test Confusion Matrix (Acc: %{test_acc*100:.2f})')
plt.tight_layout()
plt.savefig(os.path.join(save_dir, 'test_confusion_matrix.png'), dpi=300)
plt.show()
