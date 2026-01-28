import numpy as np
import cv2
import os
import matplotlib.pyplot as plt
from pre_traitement import clean_document_final
from homographie import get_four_corners, get_manual_corners, compute_homography_DLT
from Detection_ligne import find_line
from Detection_mot import find_word
from Detection_lettre import find_letter
from outils import order_points,shift_points_towards_center
from reconnaissance_model import parcourir_dossier
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Chemin de/des photos originales
input_folder = os.path.join(
    BASE_DIR,
    "images_dataset"
)
# Chemin de sortie
output_folder_clean = os.path.join(
    BASE_DIR,
    "Traitement_Step",
    "Premier_Traitement"
)
if not os.path.exists(output_folder_clean): os.makedirs(output_folder_clean) # On crée le dossier

# boucle prétraitement
for filename in os.listdir(input_folder):
    if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        full_path = os.path.join(input_folder, filename)
        result = clean_document_final(full_path)
        if result is not None:
            cv2.imwrite(os.path.join(output_folder_clean, f"clean_{filename}"), result)
        
# homographie

IMG_INPUT_clean = output_folder_clean
output_folder_HMG = os.path.join(BASE_DIR, "Traitement_Step", "homographie")
if not os.path.exists(output_folder_clean):
    os.makedirs(output_folder_clean)

for filename in os.listdir(IMG_INPUT_clean):
    if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        full_path = os.path.join(IMG_INPUT_clean, filename)
        img = cv2.imread(full_path, 0)  # Lecture en gris
        
        # Détection des contours
        edges = cv2.Canny(img, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

        contours_tries = sorted(contours, key=cv2.contourArea, reverse=True)

        if len(contours_tries) >= 2:
            contour = contours_tries[2]  # Deuxième plus grand contour
        else:
            raise ValueError("Pas assez de contours detectes")

        # Récupération des 4 points
        coins = get_four_corners(contour)
        Manuel = False
        if coins is None:
            coins = get_manual_corners(full_path)
            coins = order_points(coins)
            Manuel = True

        # si les points n'ont pas étaient trouvés on fait manuellement
        if not Manuel:
            coins = order_points(coins)
            coins = shift_points_towards_center(coins, shift=5)

        # ---------- AFFICHAGE DES 4 POINTS SUR L'IMAGE CANNY ----------
        img_canny_rgb = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)  # Convertir pour afficher en couleur
        for i, point in enumerate(coins):
            x, y = point.ravel()
            cv2.circle(img_canny_rgb, (int(x), int(y)), 8, (255, 0, 0), -1)  # Cercle bleu
            cv2.putText(img_canny_rgb, str(i+1), (int(x)+5, int(y)-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)  # Numérotation

        # ---------- HOMOGRAPHIE ----------
        hauteur, largeur = edges.shape
        pts_dst = np.array([
            [0, 0],                     # Haut-Gauche
            [largeur - 1, 0],           # Haut-Droite
            [largeur - 1, hauteur - 1], # Bas-Droite
            [0, hauteur - 1]            # Bas-Gauche
        ], dtype="float32")

        pts_source = np.array([[x, y] for x, y in coins.reshape(4, 2)], dtype="float32")
        # Calcul de la matrice H du systeme
        H = compute_homography_DLT(pts_source, pts_dst)
        # ensuite on redresse l'image
        img_warped = cv2.warpPerspective(img, H, (largeur, hauteur))

        if img_warped is not None:
            save_path = os.path.join(output_folder_HMG, filename)
            if not os.path.exists(output_folder_HMG):
                os.makedirs(output_folder_HMG)
            cv2.imwrite(save_path, img_warped)
            print(f"Homographie terminée pour {filename}")

# détection des lignes
output_folder_ligne = os.path.join(
    BASE_DIR,
    "Traitement_Step",
    "ligne"
)
if not os.path.exists(output_folder_ligne): os.makedirs(output_folder_ligne) 
ligne = find_line(output_folder_HMG, output_folder_ligne)

# detection des mots
output_folder_word = os.path.join(
    BASE_DIR,
    "Traitement_Step",
    "mots"
)
output_folder_word_noDraw = os.path.join(
    BASE_DIR,
    "Traitement_Step",
    "mot_noDraw"
)
if not os.path.exists(output_folder_word): os.makedirs(output_folder_word) 
if not os.path.exists(output_folder_word_noDraw): os.makedirs(output_folder_word_noDraw) 

words = find_word(output_folder_HMG,output_folder_word,output_folder_word_noDraw,ligne)

# dectection de mots
output_folder_letter = os.path.join(
    BASE_DIR,
    "Traitement_Step",
    "lettres"
)
if not os.path.exists(output_folder_letter): os.makedirs(output_folder_letter) 

find_letter(output_folder_word_noDraw,output_folder_letter,words)

# afficher les textes trouvée
parcourir_dossier(output_folder_letter)

print("\nTraitement terminé.")
