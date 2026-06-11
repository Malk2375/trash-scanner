# =============================================================
# train.py — Fine-tuning MobileNetV2 sur TrashNet (6 classes)
# Stratégie : feature extraction — on gèle tout sauf la dernière couche
# =============================================================

import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, random_split
import os

# --- Hyperparamètres ---
DATA_DIR = "data/trashnet"   # chemin vers les 6 dossiers
BATCH_SIZE = 32
EPOCHS = 10                  # 10 epochs suffisent pour le transfer learning
LR = 1e-3
NUM_CLASSES = 6
SAVE_PATH = "model/best_model.pth"

# --- Augmentations et normalisation ImageNet ---
# Les stats de normalisation viennent d'ImageNet (le modèle a été pré-entraîné dessus)
train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],   # moyenne ImageNet
                         [0.229, 0.224, 0.225])    # écart-type ImageNet
])

val_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# --- Chargement dataset ---
full_dataset = datasets.ImageFolder(DATA_DIR, transform=train_transforms)
# Split 80% train / 20% val
n_train = int(0.8 * len(full_dataset))
n_val = len(full_dataset) - n_train
train_set, val_set = random_split(full_dataset, [n_train, n_val])
val_set.dataset.transform = val_transforms  # val sans augmentation

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_set,   batch_size=BATCH_SIZE, shuffle=False)

print(f"Classes : {full_dataset.classes}")
print(f"Train : {n_train} images | Val : {n_val} images")

# --- Modèle : MobileNetV2 pré-entraîné ---
# STRATÉGIE FEATURE EXTRACTION :
# On charge les poids ImageNet, on gèle tout le réseau,
# puis on remplace uniquement le classifier final (1000 classes → 6)
model = models.mobilenet_v2(weights="IMAGENET1K_V1")

# Geler tous les paramètres (on ne les met pas à jour)
for param in model.parameters():
    param.requires_grad = False

# Remplacer le classifier par une tête à 6 sorties (nos 6 classes de déchets)
model.classifier[1] = nn.Linear(model.last_channel, NUM_CLASSES)

# --- Device ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device : {device}")
model = model.to(device)

# --- Loss et optimiseur ---
# On n'optimise QUE les paramètres de la nouvelle tête (requires_grad=True)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.classifier.parameters(), lr=LR)

# --- Boucle d'entraînement ---
best_val_acc = 0.0

for epoch in range(EPOCHS):
    # Phase train
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    train_acc = correct / total

    # Phase validation
    model.eval()
    val_correct, val_total = 0, 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            val_correct += (preds == labels).sum().item()
            val_total += labels.size(0)

    val_acc = val_correct / val_total
    print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {running_loss/len(train_loader):.3f} | Train acc: {train_acc:.3f} | Val acc: {val_acc:.3f}")

    # Sauvegarde du meilleur modèle
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        os.makedirs("model", exist_ok=True)
        torch.save(model.state_dict(), SAVE_PATH)
        print(f"  Meilleur modèle sauvegardé ({val_acc:.3f})")

print(f"\nEntraînement terminé. Meilleure val acc : {best_val_acc:.3f}")
print(f"Modèle sauvegardé dans {SAVE_PATH}")
