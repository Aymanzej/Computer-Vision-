import cv2
import numpy as np

def create_synthetic_document(output_path):
    # 1. Créer une toile de fond (noir/sombre)
    width, height = 800, 600
    background = np.zeros((height, width, 3), dtype=np.uint8) + 30 # Gris foncé

    # 2. Créer le "document" (blanc)
    doc_w, doc_h = 400, 500
    doc = np.ones((doc_h, doc_w, 3), dtype=np.uint8) * 255

    # 3. Ajouter du texte sur le document
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(doc, "PROJET OCR", (50, 80), font, 1.5, (0, 0, 0), 3)
    cv2.putText(doc, "Test de lecture", (50, 150), font, 1, (0, 0, 0), 2)
    cv2.putText(doc, "Document incline", (50, 200), font, 0.8, (0, 0, 0), 2)
    cv2.putText(doc, "123456789", (50, 300), font, 1, (0, 0, 0), 2)

    # 4. Appliquer une perspective (simuler l'inclinaison)
    # Coins source (le document entier)
    src_pts = np.float32([[0, 0], [doc_w, 0], [doc_w, doc_h], [0, doc_h]])
    
    # Coins destination (dans l'image de fond, avec distorsion)
    # On le place au centre mais un peu tordu
    dst_pts = np.float32([
        [200, 50],    # Haut-Gauche
        [550, 100],   # Haut-Droit
        [600, 500],   # Bas-Droit
        [150, 450]    # Bas-Gauche
    ])

    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped_doc = cv2.warpPerspective(doc, M, (width, height))

    # Masque pour copier seulement le document sur le fond
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, dst_pts.astype(int), 255)
    
    # Inverse du masque
    mask_inv = cv2.bitwise_not(mask)
    
    # Fond troué
    bg_bg = cv2.bitwise_and(background, background, mask=mask_inv)
    # Document troué (non nécessaire car warpPerspective a du noir autour, mais bon pratique)
    doc_fg = cv2.bitwise_and(warped_doc, warped_doc, mask=mask)

    final = cv2.add(bg_bg, doc_fg)

    cv2.imwrite(output_path, final)
    print(f"Image de test générée : {output_path}")

if __name__ == "__main__":
    create_synthetic_document(r"C:\Users\ZEJLI\Desktop\Computer vision\Projet_OCR_Document\images_entree\test_sythetique.jpg")
