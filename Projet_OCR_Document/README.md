# Projet OCR Document

Ce projet permet de transformer des photos de documents prises avec un angle libre (perspective) en texte numérique éditable. Il réalise automatiquement le redressement de l'image (warping), la segmentation du texte et la lecture via OCR.

## Structure du Projet

```
Projet_OCR_Document/
├── images_entree/      # Placez vos photos de documents ici
├── images_sorties/     # Les résultats (images redressées, annotées, fichiers texte)
├── scripts/
│   ├── warping.py      # Module de détection de document et transformation de perspective
│   └── ocr.py          # Module de segmentation (lignes/mots/caractères) et OCR avec Tesseract
├── main.py             # Script principal à exécuter
├── requirements.txt    # Liste des dépendances Python
└── README.md           # Ce fichier
```

## Installation

1.  **Prérequis Python :**
    Installez les bibliothèques nécessaires :
    ```bash
    pip install -r requirements.txt
    ```

2.  **Tesseract OCR :**
    Ce projet nécessite l'installation du moteur Tesseract OCR sur votre machine.
    *   **Windows :** Téléchargez l'installateur (par ex. via UB-Mannheim/tesseract). Assurez-vous d'ajouter Tesseract à votre variables d'environnement PATH système, ou modifiez le chemin dans `scripts/ocr.py`.
    *   **Langue Française :** Assurez-vous d'installer les données pour la langue française (`fra.traineddata`) lors de l'installation de Tesseract.

## Utilisation

### Lancement Automatique
Pour traiter toutes les images présentes dans le dossier `images_entree` :

```bash
python main.py
```

Les résultats seront sauvegardés dans `images_sorties` :
*   `_redresse.jpg` : L'image recadrée et vue de face.
*   `_mots.jpg` : L'image avec les mots détectés encadrés (Segmentation).
*   `_caracteres.jpg` : L'image avec tous les caractères isolés (Démonstration).
*   `_texte.txt` : Le texte extrait final.

### Lancement sur une image spécifique
```bash
python main.py --image "chemin/vers/votre/photo.jpg"
```

## Fonctionnement Technique

1.  **Redressement (Warping) :**
    *   Utilisation de Canny Edge Detection pour trouver les bords.
    *   Recherche du plus grand contour à 4 points (feuille de papier).
    *   Application d'une transformation de perspective (`cv2.warpPerspective`) pour obtenir une vue orthogonale.

2.  **Segmentation et OCR :**
    *   Utilisation de `pytesseract` pour analyser la structure de la page.
    *   Détection des blocs, lignes et mots.
    *   Isolation visuelle des caractères pour la démonstration.

## Auteur
Expert Python en Vision par Ordinateur.
