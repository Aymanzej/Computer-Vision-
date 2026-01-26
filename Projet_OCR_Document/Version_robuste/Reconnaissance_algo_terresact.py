import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import cv2
import easyocr

# On initialise le reader UNE SEULE FOIS au début (gain de temps énorme)
print("Chargement du modèle EasyOCR...")
reader = easyocr.Reader(['fr', 'en'], gpu=False)

def ocr_document(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return "Erreur : Impossible de charger l'image."

    # Prétraitement
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    print("Analyse en cours...")
    
    # --- LA MODIFICATION EST ICI ---
    # paragraph=True : Regroupe les mots en phrases/paragraphes
    # x_ths : Seuil horizontal (augmente si les mots d'une même ligne sont séparés)
    # y_ths : Seuil vertical (augmente si les lignes d'un même paragraphe sont séparées)
    results = reader.readtext(
        gray, 
        detail=0, 
        paragraph=True, 
        x_ths=0.5, 
        y_ths=0.5
    )

    # Nettoyage et jointure
    full_text = "\n\n".join(results) # Double saut de ligne pour marquer les paragraphes
    
    return full_text if full_text.strip() else "Aucun texte détecté."

# --- TEST ---
image_path = r"C:\Users\loicd\Desktop\Computer-Vision-\Projet_OCR_Document\Version_robuste\images_dataset\texte4.png"

texte_final = ocr_document(image_path)

print("-" * 30)
print("TEXTE DÉTECTÉ :")
print("-" * 30)
print(texte_final)