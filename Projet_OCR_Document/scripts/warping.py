import cv2
import numpy as np
import math

def calculate_skew_angle(image):
    """
    Estime l'angle d'inclinaison via Transformée de Hough.
    Retourne l'angle médian et l'image de visualisation avec les lignes détectées.
    """
    vis_hough = image.copy()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    
    # Paramètres Hough (ajustés pour texte)
    try:
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, 100, minLineLength=100, maxLineGap=20)
    except:
        return 0.0, vis_hough, 0

    if lines is None:
        return 0.0, vis_hough, 0
    
    angles = []
    num_lines = 0
    
    for line in lines:
        x1, y1, x2, y2 = line[0]
        dx = x2 - x1
        dy = y2 - y1
        angle = math.degrees(math.atan2(dy, dx))
        
        # Filtre: On cherche des lignes de texte horizontales (entourant 0°)
        if abs(angle) < 45:
            angles.append(angle)
            cv2.line(vis_hough, (x1, y1), (x2, y2), (0, 0, 255), 2) # Ligne Rouge
            num_lines += 1
            
    if not angles:
        return 0.0, vis_hough, 0
    
    median_angle = np.median(angles)
    return median_angle, vis_hough, num_lines

def redresser_document(image_path, output_path=None, return_details=False):
    """
    1. Deskew (Hough Transform).
    2. Reconstruction Contours (Nettoyage).
    Retourne: ImageReconstruite, Metadata(Dict)
    """
    image = cv2.imread(image_path)
    if image is None:
        return None if not return_details else (None, {})

    print("   [Warping] Analyse Orientation (Hough Lines P)...")
    
    # 1. Calcul et Correction Angle
    angle, vis_hough, nb_lines = calculate_skew_angle(image)
    print(f"   [Warping] Angle détecté : {angle:.2f} degrés ({nb_lines} lignes témoin)")
    
    meta = {
        'angle_detecte': angle,
        'method': 'HoughLinesP',
        'nb_lines': nb_lines,
        # On ne stocke pas vis_hough ici pour éviter trop de mémoire objet, on le sauvegarde direct
    }
    
    if output_path:
        base, ext = output_path.rsplit('.', 1)
        # On sauve le debug visuel
        # Pas besoin d'être très propre sur le path, c'est du debug
        # cv2.imwrite(output_path.replace('.png', '_hough.png'), vis_hough) 

    # Rotation Correction
    corrected_img = image
    if abs(angle) > 0.5:
        (h, w) = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        corrected_img = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        print(f"   [Warping] Correction appliquée.")
        meta['correction'] = 'OUI'
    else:
        meta['correction'] = 'NON'

    # 2. Reconstruction Propre (Contours)
    print("   [Warping] Extraction Contours & Reconstruction (Noir/Blanc)...")
    gray = cv2.cvtColor(corrected_img, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 9, 75, 75)
    
    thresh = cv2.adaptiveThreshold(
        gray, 255, 
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY_INV, 
        21, 10
    )

    cnts, hierarchy = cv2.findContours(thresh, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    
    h, w = image.shape[:2]
    reconstructed = np.ones((h, w, 3), dtype=np.uint8) * 255
    
    if hierarchy is not None:
        hierarchy = hierarchy[0]
        for i, c in enumerate(cnts):
            area = cv2.contourArea(c)
            # On abaisse le seuil min pour garder les points (.) et virgules (,)
            if area < 2 or area > (w*h*0.9): continue
            
            parent_idx = hierarchy[i][3]
            if parent_idx == -1: 
                cv2.drawContours(reconstructed, [c], -1, (0, 0, 0), -1)
            else: 
                cv2.drawContours(reconstructed, [c], -1, (255, 255, 255), -1)

    print("   [Warping] Terminé.")
    
    if output_path:
        cv2.imwrite(output_path, reconstructed)
        
    if return_details:
        return reconstructed, meta
    return reconstructed

def auto_deskew(image): return image
def enhance_image_for_ocr(image): return image
