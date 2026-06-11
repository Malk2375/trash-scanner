# CLAUDE.md — Projet M106 : Tri des déchets ♻️

## Contexte
Projet de fin de module M106 Intro ML/DL (NeekoCode).
Sujet : **classification d'images de déchets** (verre / plastique / carton / métal…) par transfer learning.
Délai serré (~1,5 jours), donc : **simple, qui marche, déployé**.

---

## Objectif final
Une application web où l'utilisateur uploade une photo d'un déchet
→ le modèle répond : **"Plastique 🟡 — confiance 91%"** + la bonne poubelle à utiliser.

---

## Stack technique (imposée, ne pas changer)

| Couche | Outil |
|---|---|
| Modèle | PyTorch + **MobileNetV2** pré-entraîné ImageNet (torchvision) |
| Training | Script Python simple (`train.py`) |
| Dataset | **TrashNet** — 6 classes : cardboard, glass, metal, paper, plastic, trash |
| API | **FastAPI** avec un endpoint `/predict` (POST, image en multipart) |
| Front | HTML/CSS/JS vanilla dans un dossier `static/` (servi par FastAPI) |
| Déploiement | **Hugging Face Spaces** (SDK : Docker ou Gradio) |

**Pourquoi MobileNetV2 ?** Léger, rapide à fine-tuner, tourne sur CPU. Parfait pour le délai.

---

## Architecture du projet

```
trash-classifier/
├── CLAUDE.md              ← ce fichier
├── README.md              ← à générer (voir section livrables)
├── requirements.txt
│
├── data/
│   └── trashnet/          ← dataset décompressé (6 sous-dossiers)
│       ├── cardboard/
│       ├── glass/
│       ├── metal/
│       ├── paper/
│       ├── plastic/
│       └── trash/
│
├── train.py               ← script d'entraînement
├── model/
│   └── best_model.pth     ← poids sauvegardés après training
│
├── app.py                 ← serveur FastAPI
├── static/
│   └── index.html         ← front (upload + affichage résultat)
│
└── Dockerfile             ← pour HF Spaces
```

---

## Étape 1 — Télécharger le dataset TrashNet

```python
# Dans un script ou notebook, télécharger depuis Kaggle ou HuggingFace
# URL Kaggle : https://www.kaggle.com/datasets/asdasdasasdas/garbage-classification
# Ou via HuggingFace datasets : garythung/trashnet
# Les images sont déjà séparées en 6 dossiers — utiliser tels quels
```

**Alternative si Kaggle pose problème :**
```bash
pip install datasets
python -c "from datasets import load_dataset; ds = load_dataset('garythung/trashnet'); print(ds)"
```

---

## Étape 2 — train.py (script d'entraînement)

Créer `train.py` avec exactement cette logique, **commentée ligne par ligne** :

```python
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
        print(f"  ✅ Meilleur modèle sauvegardé ({val_acc:.3f})")

print(f"\nEntraînement terminé. Meilleure val acc : {best_val_acc:.3f}")
print(f"Modèle sauvegardé dans {SAVE_PATH}")
```

**Note sur la décision Architect :**
> On utilise la **feature extraction** (geler tout) plutôt que le fine-tuning partiel.
> Justification : TrashNet ressemble aux images ImageNet (objets du quotidien, bien éclairés).
> La feature extraction suffit + c'est 10x plus rapide à entraîner = parfait pour le délai.
> Si le domaine était très éloigné (ex : radios médicales), on aurait dégelé les derniers blocs.

---

## Étape 3 — app.py (serveur FastAPI)

Créer `app.py`, **commenté** :

```python
# =============================================================
# app.py — API FastAPI pour la classification de déchets
# Endpoint : POST /predict (image) → classe + confiance
# =============================================================

from fastapi import FastAPI, File, UploadFile
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
import torch
import torch.nn.functional as F
from torchvision import transforms, models
import torch.nn as nn
from PIL import Image
import io

app = FastAPI(title="Trash Classifier API")

# --- Classes et emojis pour l'affichage ---
CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
CLASS_INFO = {
    "cardboard": {"fr": "Carton", "emoji": "📦", "poubelle": "Poubelle jaune (recyclage)"},
    "glass":     {"fr": "Verre",  "emoji": "🍾", "poubelle": "Conteneur à verre"},
    "metal":     {"fr": "Métal",  "emoji": "🥫", "poubelle": "Poubelle jaune (recyclage)"},
    "paper":     {"fr": "Papier", "emoji": "📄", "poubelle": "Poubelle jaune (recyclage)"},
    "plastic":   {"fr": "Plastique", "emoji": "🧴", "poubelle": "Poubelle jaune (recyclage)"},
    "trash":     {"fr": "Ordures",   "emoji": "🗑️", "poubelle": "Poubelle noire (ordures ménagères)"},
}

# --- Chargement du modèle au démarrage ---
def load_model(path="model/best_model.pth"):
    model = models.mobilenet_v2(weights=None)  # pas besoin de retélécharger les poids ImageNet
    model.classifier[1] = nn.Linear(model.last_channel, 6)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()  # mode inférence (désactive dropout, batchnorm en mode train)
    return model

model = load_model()

# --- Preprocessing identique à l'entraînement ---
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Reçoit une image, retourne la classe prédite + confiance + info poubelle.
    """
    # Lire et décoder l'image uploadée
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")

    # Appliquer le preprocessing
    tensor = transform(image).unsqueeze(0)  # ajouter la dimension batch

    # Inférence
    with torch.no_grad():
        logits = model(tensor)
        probs  = F.softmax(logits, dim=1)   # convertir en probabilités
        conf, pred_idx = torch.max(probs, 1)

    classe = CLASS_NAMES[pred_idx.item()]
    info   = CLASS_INFO[classe]

    return JSONResponse({
        "classe":   classe,
        "label_fr": info["fr"],
        "emoji":    info["emoji"],
        "poubelle": info["poubelle"],
        "confiance": round(conf.item() * 100, 1)  # en %
    })

# Servir le front HTML depuis le dossier static/
app.mount("/", StaticFiles(directory="static", html=True), name="static")
```

---

## Étape 4 — static/index.html (front)

Créer un fichier HTML **simple** (pas de framework) :
- Zone de drag-and-drop ou bouton "choisir une image"
- Aperçu de l'image uploadée
- Affichage du résultat : emoji + label français + confiance + quelle poubelle
- Style minimal mais propre (CSS inline ou dans `<style>`)

---

## Étape 5 — requirements.txt

```
torch>=2.0
torchvision>=0.15
fastapi>=0.100
uvicorn[standard]>=0.23
python-multipart>=0.0.6
Pillow>=9.0
```

---

## Étape 6 — Dockerfile (pour HF Spaces)

```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 7860
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
```

HF Spaces utilise le port **7860** par défaut.

---

## Étape 7 — README.md (livrable)

Générer un README.md avec :
1. Description du projet (1 paragraphe)
2. Stack technique
3. **Décision Architect documentée** : pourquoi feature extraction et pas fine-tuning ?
4. Instructions pour lancer en local :
   ```bash
   pip install -r requirements.txt
   python train.py
   uvicorn app:app --reload
   ```
5. Lien vers le déploiement HF Spaces
6. Résultats : accuracy obtenue sur la validation

---

## Critères de réussite (par ordre de priorité)

1. ✅ `train.py` tourne sans erreur et sauvegarde un modèle
2. ✅ `app.py` répond correctement sur `/predict`
3. ✅ Le front affiche le résultat joliment
4. ✅ Déployé sur HF Spaces et accessible via URL
5. ✅ README explique les décisions (pas juste "ça marche")

---

## Ce qu'on évite (pour tenir le délai)

- ❌ Pas de base de données
- ❌ Pas d'authentification
- ❌ Pas de logging complexe
- ❌ Pas de tests unitaires
- ❌ Pas de CI/CD

---

## Rappel décision Architect pour la soutenance

**Question attendue :** *"Feature extraction ou fine-tuning, et pourquoi ?"*

**Réponse :** TrashNet contient des photos classiques d'objets du quotidien, très proches du domaine ImageNet sur lequel MobileNetV2 a été pré-entraîné. Les features extraites par le backbone sont donc déjà pertinentes → on n'a besoin de ré-entraîner que la tête de classification. C'est plus rapide (quelques minutes vs plusieurs heures) et évite l'overfitting sur un petit dataset. Si on avait eu des images très éloignées d'ImageNet (radios médicales, images satellite), on aurait dégelé les derniers blocs convolutifs (fine-tuning partiel).