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
        
# homographie manuelle

IMG_INPUT_clean = output_folder_clean
output_folder_HMG = os.path.join(
    BASE_DIR,
    "Traitement_Step",
    "homographie"
)
if not os.path.exists(output_folder_clean): os.makedirs(output_folder_clean) 

for filename in os.listdir(IMG_INPUT_clean):
    if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        full_path = os.path.join(IMG_INPUT_clean, filename)
        img = cv2.imread(full_path,0)
        # Appel de votre fonction
        edges = cv2.Canny(img, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        
        img_dessin = img.copy()
        contours_tries = sorted(contours, key=cv2.contourArea, reverse=True)

        
        # Récupération des 4 points
        # Deuxième plus grand contour
        if len(contours_tries) >= 2:
            contour = contours_tries[2]
        else:
            raise ValueError("Pas assez de contours detectes")
        # Récupération des 4 points
        coins = get_four_corners(contour)
        Manuel = False
        if coins is None :
            coins = get_manual_corners(full_path)
            coins = order_points(coins)
            Manuel = True
        # Si les points ont étaient choisis automatiquement, les rapprochées du centre pour éviter les erreurs   
        if Manuel == False:
            coins = order_points(coins)
            coins = shift_points_towards_center(coins, shift=5)
            
        hauteur,largeur = edges.shape
        pts_dst = np.array([
                        [0, 0],                     # Correspond au Haut-Gauche
                        [largeur -1 , 0],               # Correspond au Haut-Droite
                        [largeur -1 , hauteur -1 ],         # Correspond au Bas-Droite
                        [0, hauteur -1]                # Correspond au Bas-Gauche
                        ], dtype="float32")
        
        pts_source = np.zeros((4,2))
        
        for i in range(len(coins)):
            x,y = coins[i].ravel()
            pts_source[i,0] = x 
            pts_source[i,1] = y
        
        H = compute_homography_DLT(pts_source,pts_dst)
        img_warped = cv2.warpPerspective(img, H, (largeur, hauteur))

        if img_warped is not None:
            # CORRECTION : Créer le chemin complet du fichier de sortie
            save_path = os.path.join(output_folder_HMG, filename)
            # Vérifier si le dossier existe (au cas où)
            if not os.path.exists(output_folder_HMG):
                os.makedirs(output_folder_HMG)
                
            # OpenCV utilise l'extension de 'save_path' pour savoir comment encoder
            cv2.imwrite(save_path, img_warped)
            print("homographie terminée")

# détection des lignes
output_folder_ligne = os.path.join(
    BASE_DIR,
    "Traitement_Step",
    "ligne"
)
if not os.path.exists(output_folder_ligne): os.makedirs(output_folder_ligne) 
ligne = find_line(output_folder_HMG, output_folder_ligne)

# # detection des mots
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

# # dectection de mots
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
