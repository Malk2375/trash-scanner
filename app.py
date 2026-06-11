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
    "cardboard": {"fr": "Carton",     "emoji": "📦", "poubelle": "Poubelle jaune (recyclage)"},
    "glass":     {"fr": "Verre",      "emoji": "🍾", "poubelle": "Conteneur à verre"},
    "metal":     {"fr": "Métal",      "emoji": "🥫", "poubelle": "Poubelle jaune (recyclage)"},
    "paper":     {"fr": "Papier",     "emoji": "📄", "poubelle": "Poubelle jaune (recyclage)"},
    "plastic":   {"fr": "Plastique",  "emoji": "🧴", "poubelle": "Poubelle jaune (recyclage)"},
    "trash":     {"fr": "Ordures",    "emoji": "🗑️", "poubelle": "Poubelle noire (ordures ménagères)"},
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
        "classe":    classe,
        "label_fr":  info["fr"],
        "emoji":     info["emoji"],
        "poubelle":  info["poubelle"],
        "confiance": round(conf.item() * 100, 1)  # en %
    })

# Servir le front HTML depuis le dossier static/
app.mount("/", StaticFiles(directory="static", html=True), name="static")
