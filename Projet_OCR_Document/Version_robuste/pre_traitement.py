import cv2
import numpy as np

def clean_document_final(image_path):
    img = cv2.imread(image_path)
    if img is None: return None
    
    # 1. Conversion en Gris
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 2. Estimation du fond (Background) pour corriger l'éclairage
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 21))
    bg = cv2.morphologyEx(gray, cv2.MORPH_DILATE, kernel)
    
    # 3. Normalisation (Division)
    # On obtient une image où le fond est très blanc (255)
    norm = cv2.divide(gray, bg, scale=255)
    
    # 4. SEUILLAGE : Convertir les pixels gris en NOIR (0)
    # Pour que le texte soit noir et le fond blanc, on utilise THRESH_BINARY.
    # Si tu veux inverser (texte blanc sur fond noir), utilise THRESH_BINARY_INV.
    binary = cv2.adaptiveThreshold(
        norm, 255, 
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY, 15, 1 # C=18 est la constante de soustraction
    )
    
    # 5. NETTOYAGE FINAL (Composantes connexes)
    # L'image 'binary' a déjà le texte en noir (0) et le fond en blanc (255).
    # On inverse pour que connectedComponents analyse les formes (le texte)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(cv2.bitwise_not(binary), connectivity=8)
    
    # Créer un canevas blanc pur
    output = np.full(binary.shape, 255, dtype=np.uint8)
    
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        
        # On ne dessine en NOIR (0) que les formes qui passent le filtre
        if area > 6 and (w > 2 or h > 2):
            output[labels == i] = 0
    
    return output
