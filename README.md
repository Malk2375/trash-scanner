# Trash Classifier ♻️

Classification automatique de déchets par deep learning — projet M106 Intro ML/DL (NeekoCode).

Uploadez une photo d'un déchet et le modèle vous indique de quelle matière il s'agit (carton, verre, métal, papier, plastique, ordures) ainsi que la poubelle à utiliser, avec un score de confiance.

---

## Stack technique

| Couche | Outil |
|---|---|
| Modèle | PyTorch + MobileNetV2 pré-entraîné ImageNet |
| Dataset | TrashNet — 6 classes (cardboard, glass, metal, paper, plastic, trash) |
| API | FastAPI — endpoint POST `/predict` |
| Front | HTML/CSS/JS vanilla |
| Déploiement | Hugging Face Spaces (Docker) |

---

## Décision Architect : Feature Extraction vs Fine-Tuning

**Choix retenu : Feature Extraction** — on gèle tout le backbone MobileNetV2 et on entraîne uniquement la tête de classification (1 couche linéaire, 6 sorties).

**Pourquoi ?**
TrashNet contient des photos classiques d'objets du quotidien (bouteilles, boîtes, sacs…), très proches du domaine ImageNet sur lequel MobileNetV2 a été pré-entraîné. Les features extraites par le backbone sont donc déjà pertinentes pour notre tâche — on n'a besoin de ré-entraîner que la tête.

**Avantages concrets :**
- Entraînement en quelques minutes sur CPU (vs plusieurs heures en fine-tuning complet)
- Risque d'overfitting réduit sur un petit dataset (~2500 images)
- Résultats comparables au fine-tuning sur ce domaine proche

**Quand aurait-on choisi le fine-tuning partiel ?** Si les images étaient très éloignées d'ImageNet (radios médicales, images satellite, microscopie), on aurait dégelé les derniers blocs convolutifs pour adapter les features bas-niveau.

---

## Lancer en local

```bash
# 1. Installer les dépendances
pip install -r requirements.txt

# 2. Télécharger le dataset TrashNet (voir section Dataset)
# Les images doivent être dans data/trashnet/{cardboard,glass,metal,paper,plastic,trash}/

# 3. Entraîner le modèle (~10 epochs, quelques minutes sur CPU)
python train.py

# 4. Lancer l'API
uvicorn app:app --reload

# 5. Ouvrir http://localhost:8000
```

---

## Télécharger le dataset TrashNet

**Option A — HuggingFace Datasets (recommandé) :**
```python
from datasets import load_dataset
ds = load_dataset("garythung/trashnet")
```

**Option B — Kaggle :**
```bash
kaggle datasets download -d asdasdasasdas/garbage-classification
unzip garbage-classification.zip -d data/trashnet
```

---

## Déploiement Hugging Face Spaces

L'application tourne sur HF Spaces via Docker (port 7860).

Lien : *(à compléter après déploiement)*

---

## Résultats

| Métrique | Valeur |
|---|---|
| Val accuracy | **87.0%** |
| Epochs | 10 (meilleur à l'epoch 7) |
| Device | CPU |
| Temps d'entraînement | ~10 min |
