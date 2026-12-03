# Détection du cancer du sein par réseau de neurones convolutif

> **FR** · Classification binaire d'images histopathologiques (tissu cancéreux / tissu sain) avec un CNN entraîné de zéro sous TensorFlow / Keras.
>
> **EN** · Binary classification of histopathology images (cancerous / healthy tissue) using a CNN trained from scratch with TensorFlow / Keras.

<p align="left">
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white" alt="TensorFlow"/>
  <img src="https://img.shields.io/badge/Keras-D00000?style=flat-square&logo=keras&logoColor=white" alt="Keras"/>
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white" alt="Jupyter"/>
  <img src="https://img.shields.io/badge/Statut-en_cours-orange?style=flat-square" alt="Work in progress"/>
</p>

[🇫🇷 Français](#-français) · [🇬🇧 English](#-english)

> ⚕️ **Avertissement** · Projet **pédagogique**. Ce modèle n'est ni validé cliniquement ni destiné à un
> usage diagnostique. Aucune décision médicale ne doit s'appuyer sur ses sorties.

---

## 🇫🇷 Français

### 🎯 Objectif

Entraîner un réseau de neurones convolutif à distinguer, sur des images de tissu mammaire,
les échantillons **cancéreux** des échantillons **sains**.

L'intérêt pédagogique du projet est double : construire une architecture CNN de bout en bout,
et surtout **mesurer honnêtement ses limites** sur un jeu de données de taille réduite.

### 📊 Données

| Élément | Valeur |
|---|---|
| Images totales utilisées | **2 372** |
| Répartition train / validation | 1 898 / 474 (split 80 / 20) |
| Classes | 2 — `Cancer` / `Negative` |
| Sous-ensemble équilibré `data_2/` | 410 images par classe |
| Format d'entrée | JPEG redimensionné en **150 × 150 × 3** |

```
breast_cancer_public_data-main/
├── data/            # Découpage train / valid / test
└── data_2/
    ├── Cancer/      # 410 images
    └── Negative/    # 410 images
data.csv             # Chemins d'images + étiquettes
labels.csv           # Correspondance chemin → classe
```

### 🧠 Architecture du modèle

Trois blocs convolutifs à profondeur croissante, puis un classifieur dense :

```
Entrée (150 × 150 × 3)
   ↓
Conv2D(32, 3×3, relu)  →  MaxPooling2D(2×2)
Conv2D(64, 3×3, relu)  →  MaxPooling2D(2×2)
Conv2D(128, 3×3, relu) →  MaxPooling2D(2×2)
   ↓
Flatten
Dense(512, relu)
Dense(1, sigmoid)      →  probabilité de cancer
```

### ⚙️ Paramètres d'entraînement

| Paramètre | Valeur |
|---|---|
| Optimiseur | **RMSprop**, learning rate `1e-4` |
| Fonction de perte | `binary_crossentropy` |
| Métrique | `accuracy` |
| Taille de lot | 32 |
| Époques (maximum) | 50 |
| Régularisation | **EarlyStopping** sur `val_loss`, `patience=5` |
| Prétraitement | Normalisation `rescale=1./255` |

Le learning rate volontairement faible (`1e-4`) et l'arrêt précoce visent à limiter le surapprentissage,
risque élevé sur un jeu de données de cette taille.

### 📈 Résultats obtenus

| Métrique | Valeur |
|---|---|
| Meilleure **accuracy en validation** | **≈ 0,68** |
| Accuracy en entraînement | 0,66 – 0,81 (instable d'une époque à l'autre) |
| `val_loss` | plateau autour de 0,62 |

**Lecture honnête de ces chiffres :** avec deux classes équilibrées, le hasard donne 0,50.
Le modèle apprend donc un signal réel, mais **68 % reste insuffisant** pour un usage sérieux.
La `val_loss` plafonne tandis que l'accuracy d'entraînement oscille : le modèle a atteint
la limite de ce qu'il peut extraire dans cette configuration.

### 🔭 Pistes d'amélioration identifiées

Ces limites sont diagnostiquées, pas subies. Les leviers par ordre d'impact attendu :

1. **Transfer learning** — repartir d'un `ResNet50` ou `EfficientNet` pré-entraîné sur ImageNet
   plutôt que d'entraîner de zéro sur 2 372 images. C'est le levier le plus fort.
2. **Augmentation de données** — rotations, symétries, variations de zoom et de luminosité.
   `ImageDataGenerator` est déjà en place mais n'applique qu'un rescale.
3. **Régularisation** — `Dropout` et `BatchNormalization` entre les blocs denses.
4. **Métriques adaptées** — en contexte médical, le **rappel** (limiter les faux négatifs) et
   l'**AUC** importent bien plus que l'accuracy brute.
5. **Évaluation finale** sur le sous-ensemble `test/`, encore inexploité.

### ⚙️ Reproduire

**Prérequis :** Python 3.10+, et un GPU fortement recommandé.

```bash
git clone https://github.com/nathankindo008-dot/prediction_breast_cancer.git
cd prediction_breast_cancer

python -m venv venv
source venv/bin/activate        # Windows : venv\Scripts\activate
pip install -r requirements.txt

jupyter notebook model.ipynb
```

> ⚠️ Le dépôt pèse environ **205 Mo** (4 200 images). Pour cloner uniquement le code :
> `git clone --depth 1 --filter=blob:limit=1m`

---

## 🇬🇧 English

### 🎯 Purpose

Train a convolutional neural network to tell **cancerous** from **healthy** breast tissue samples.

The project has a double learning goal: build a CNN architecture end to end, and — more importantly —
**honestly measure its limits** on a small dataset.

### 📊 Data

| Item | Value |
|---|---|
| Images used | **2,372** |
| Train / validation split | 1,898 / 474 (80 / 20) |
| Classes | 2 — `Cancer` / `Negative` |
| Balanced subset `data_2/` | 410 images per class |
| Input format | JPEG resized to **150 × 150 × 3** |

### 🧠 Model architecture

Three convolutional blocks of increasing depth, then a dense classifier:

```
Input (150 × 150 × 3)
   ↓
Conv2D(32, 3×3, relu)  →  MaxPooling2D(2×2)
Conv2D(64, 3×3, relu)  →  MaxPooling2D(2×2)
Conv2D(128, 3×3, relu) →  MaxPooling2D(2×2)
   ↓
Flatten → Dense(512, relu) → Dense(1, sigmoid)
```

### ⚙️ Training setup

| Parameter | Value |
|---|---|
| Optimiser | **RMSprop**, learning rate `1e-4` |
| Loss | `binary_crossentropy` |
| Batch size | 32 |
| Max epochs | 50 |
| Regularisation | **EarlyStopping** on `val_loss`, `patience=5` |
| Preprocessing | `rescale=1./255` normalisation |

### 📈 Results

| Metric | Value |
|---|---|
| Best **validation accuracy** | **≈ 0.68** |
| Training accuracy | 0.66 – 0.81 (unstable across epochs) |
| `val_loss` | plateaus around 0.62 |

**Reading these numbers honestly:** with two balanced classes, chance sits at 0.50. The model does learn
a real signal, but **68% is not good enough** for any serious use. Validation loss plateaus while training
accuracy oscillates — the model has hit the ceiling of what this configuration can extract.

### 🔭 Identified improvements

These limits are diagnosed, not accepted. Levers by expected impact:

1. **Transfer learning** — start from a pre-trained `ResNet50` or `EfficientNet` instead of training
   from scratch on 2,372 images. Biggest lever by far.
2. **Data augmentation** — rotations, flips, zoom and brightness jitter. `ImageDataGenerator` is already
   wired in but currently only rescales.
3. **Regularisation** — `Dropout` and `BatchNormalization` between dense blocks.
4. **Better metrics** — in a medical setting, **recall** (limiting false negatives) and **AUC** matter
   far more than raw accuracy.
5. **Final evaluation** on the still-unused `test/` subset.

### ⚙️ Reproduce

```bash
git clone https://github.com/nathankindo008-dot/prediction_breast_cancer.git
cd prediction_breast_cancer
pip install -r requirements.txt
jupyter notebook model.ipynb
```

> ⚠️ The repository is roughly **205 MB** (4,200 images).

---

## 🎓 Contexte · Context

Projet de machine learning appliqué à l'imagerie médicale — **ENSEA Abidjan**.
Applied machine learning on medical imaging — **ENSEA Abidjan**.

## 👤 Auteur · Author

**KINDO Pawentaore Nathan** — ENSEA, Abidjan 🇨🇮
[![GitHub](https://img.shields.io/badge/GitHub-nathankindo008--dot-181717?style=flat-square&logo=github)](https://github.com/nathankindo008-dot)
