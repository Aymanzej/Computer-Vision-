import numpy as np
import cv2
import os
from skimage.feature import hog

# =========================
# Chargement des centroides
# =========================
centroids = np.load("centroids/centroids_hog.npz")

# =========================
# Sample -> caractère
# =========================
def sample_to_char(sample_name):
    idx = int(sample_name.replace("Sample", ""))
    idx -= 1

    if 0 <= idx <= 9:
        return str(idx)
    elif 10 <= idx <= 35:
        return chr(ord('A') + (idx - 10))
    elif 36 <= idx <= 61:
        return chr(ord('a') + (idx - 36))
    else:
        return "?"

# =========================
# HOG
# =========================
def compute_hog_features(img):
    img = cv2.resize(img, (64, 64))
    return hog(
        img,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm='L2-Hys',
        visualize=False
    )

# =========================
# Classification
# =========================
def classify(img):
    vec = compute_hog_features(img)
    best_cls = None
    best_dist = float("inf")

    for cls in centroids.files:
        centroid = centroids[cls]
        dist = np.linalg.norm(vec - centroid)
        if dist < best_dist:
            best_dist = dist
            best_cls = cls

    return best_cls

# =========================
# Classification d'un mot
# =========================
def classify_folder(folder_path):
    lettres = []

    for filename in os.listdir(folder_path):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            img = cv2.imread(os.path.join(folder_path, filename), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue

            lettres.append(sample_to_char(classify(img)))

    return "".join(lettres)

# =========================
# Extraction line / word
# =========================
def extraire_line_word(nom):
    parts = nom.split("_")
    line = int(parts[parts.index("line") + 1])
    word = int(parts[parts.index("word") + 1])
    return line, word

# =========================
# Parcours GLOBAL (corrigé)
# =========================
def parcourir_dossier(dossier):
    i = 1
    for sd in os.listdir(dossier):
        chemin_sd = os.path.join(dossier, sd)
        if not os.path.isdir(chemin_sd):
            continue

        print(f"--- texte {i} ---")
        
        # RÉINITIALISATION pour chaque nouveau texte
        ligne_courante = None
        mots_ligne = []

        sous_dossiers = [d for d in os.listdir(chemin_sd) if os.path.isdir(os.path.join(chemin_sd, d))]
        sous_dossiers.sort(key=lambda x: (-extraire_line_word(x)[0], extraire_line_word(x)[1]))

        for ssd in sous_dossiers:
            chemin_ssd = os.path.join(chemin_sd, ssd)
            line, word = extraire_line_word(ssd)

            if ligne_courante is not None and line != ligne_courante:
                print(" ".join(mots_ligne))
                mots_ligne = []

            mots_ligne.append(classify_folder(chemin_ssd))
            ligne_courante = line

        # Affichage de la dernière ligne du texte actuel
        if mots_ligne:
            print(" ".join(mots_ligne))
        
        i += 1