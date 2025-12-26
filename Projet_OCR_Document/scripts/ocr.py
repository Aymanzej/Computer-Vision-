import os
import cv2
import numpy as np
import pytesseract
from pytesseract import Output

# Configuration Tesseract (Windows)
# Si Tesseract n'est pas dans le PATH, on force le chemin :
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# Correction de la variable d'environnement TESSDATA_PREFIX
TESSDATA_PREFIX = r'C:\Program Files\Tesseract-OCR\tessdata'
os.environ['TESSDATA_PREFIX'] = TESSDATA_PREFIX

def check_lang_available(lang_request='fra+eng'):
    """
    Vérifie si les langues demandées sont disponibles.
    Retourne la chaîne de langue corrigée.
    """
    try:
        available = pytesseract.get_languages(config='')
        if not available:
            return 'eng'
    except:
        return 'eng'

    requested = lang_request.split('+')
    valid = [l for l in requested if l in available]
    
    if not valid:
        print(f"⚠️  Langues {lang_request} introuvables. Utilisation de 'eng'.")
        return 'eng'
    
    return "+".join(valid)

def auto_rotate(image):
    """
    Détecte l'orientation et redresse l'image si nécessaire via OSD.
    """
    try:
        osd = pytesseract.image_to_osd(image)
        angle = int(osd.split('\nRotate: ')[1].split('\n')[0])
        if angle == 90:
            return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        elif angle == 180:
            return cv2.rotate(image, cv2.ROTATE_180)
        elif angle == 270:
            return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    except:
        pass
    return image

def traiter_ocr_hierarchique(image_path, output_dir=None, lang='fra+eng'):
    """
    Exécute l'OCR en suivant la hiérarchie : Lignes -> Mots -> Lettres.
    1. Détecte les données (Mots, Lignes).
    2. Détecte les caractères individuels.
    3. Reconstitue le texte.
    4. Génère une visualisation complète et des images segmentées.
    """
    # 0. Chargement et Préparation
    img = cv2.imread(image_path)
    if img is None:
        return "Erreur lecture image", None

    # Redressement (Rotation auto)
    img = auto_rotate(img)
    
    # Initialisation des 3 images de visualisation séparées
    vis_lines = img.copy()
    vis_words = img.copy()
    vis_chars = img.copy()
    
    h_img, w_img, _ = img.shape
    
    # Création du dossier de segmentation si demandé
    seg_dir = None
    if output_dir:
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        seg_dir = os.path.join(output_dir, f"{base_name}_segments")
        os.makedirs(seg_dir, exist_ok=True)
        print(f"   [Segmentation] Dossier de sortie : {seg_dir}")

    # Validation langue
    lang = check_lang_available(lang)
    config_tess = r'--oem 3 --psm 3'

    # ---------------------------------------------------------
    # 1. RÉCUPÉRATION DES CARACTÈRES (image_to_boxes)
    # ---------------------------------------------------------
    print("   [OCR] Analyse fine (Lettres)...")
    boxes_chars_raw = pytesseract.image_to_boxes(img, lang=lang)
    all_chars = []
    
    if boxes_chars_raw:
        for b in boxes_chars_raw.splitlines():
            b = b.split(' ')
            if len(b) < 6: continue
            # Format: char, x_left, y_bottom, x_right, y_top, page
            char_txt = b[0]
            x1 = int(b[1])
            y1_tess = int(b[2])
            x2 = int(b[3])
            y2_tess = int(b[4])
            
            # Conversion coordonnées
            y1 = h_img - y2_tess
            y2 = h_img - y1_tess
            
            all_chars.append({
                'text': char_txt,
                'box': [x1, y1, x2, y2], # x1, y1, x2, y2
                'center': [(x1+x2)/2, (y1+y2)/2]
            })
            
            # Dessin Lettres (Rouge) sur l'image spécifique
            cv2.rectangle(vis_chars, (x1, y1), (x2, y2), (0, 0, 255), 1)

    # ---------------------------------------------------------
    # 2. DÉTECTION HIÉRARCHIQUE (LIGNES & MOTS)
    # ---------------------------------------------------------
    print("   [OCR] Analyse de la structure (Lignes & Mots)...")
    data = pytesseract.image_to_data(img, output_type=Output.DICT, lang=lang, config=config_tess)
    
    n_boxes = len(data['text'])
    structure_texte = {} # Clé: unique_line_id, Valeur: info ligne
    
    # Couleurs
    COLOR_LINE = (255, 0, 0)   # Bleu
    COLOR_WORD = (0, 255, 0)   # Vert

    for i in range(n_boxes):
        confidence = int(data['conf'][i])
        # Filtre de base : niveau 5 = mot, conf != -1
        if data['level'][i] == 5 and confidence > 0:
            text = data['text'][i].strip()
            if not text:
                continue

            # Géométrie du Mot
            x, y, w, h = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
            word_box = [x, y, x+w, y+h]
            
            # Identifiant unique de ligne
            unique_line_id = (data['block_num'][i], data['par_num'][i], data['line_num'][i])
            
            if unique_line_id not in structure_texte:
                structure_texte[unique_line_id] = {
                    'bbox': [x, y, x+w, y+h], # Init global line bbox
                    'words': []
                }
            
            # Mise à jour bbox de la ligne
            l_bbox = structure_texte[unique_line_id]['bbox']
            structure_texte[unique_line_id]['bbox'] = [
                min(l_bbox[0], x),
                min(l_bbox[1], y),
                max(l_bbox[2], x+w),
                max(l_bbox[3], y+h)
            ]
            
            # Associer les caractères à ce mot (Overlap)
            word_chars = []
            # On cherche les chars dont le CENTRE est dans la bbox du mot
            for idx, c in enumerate(all_chars):
                cx, cy = c['center']
                # On ajoute une petite marge de tolérance (padding)
                if (x - 2 <= cx <= x + w + 2) and (y - 2 <= cy <= y + h + 2):
                    word_chars.append(c)
            
            # Ajout du mot
            structure_texte[unique_line_id]['words'].append({
                'text': text,
                'box': word_box,
                'chars': word_chars
            })

            # Dessin Mot (Vert) sur image spécifique
            cv2.rectangle(vis_words, (x, y), (x + w, y + h), COLOR_WORD, 2)

    # ---------------------------------------------------------
    # 3. SAUVEGARDE DES SEGMENTATIONS ET DESSIN LIGNES
    # ---------------------------------------------------------
    sorted_keys = sorted(structure_texte.keys())
    full_text = ""
    
    current_block = -1
    current_para = -1
    
    line_counter = 0
    
    for key in sorted_keys:
        line_data = structure_texte[key]
        l_bbox = line_data['bbox']
        
        # Dessin Ligne (Bleu) sur image spécifique
        cv2.rectangle(vis_lines, (l_bbox[0], l_bbox[1]), (l_bbox[2], l_bbox[3]), COLOR_LINE, 3)
        
        # Mise à jour texte complet
        block, para, line = key
        if block != current_block or para != current_para:
            if full_text: full_text += "\n"
        
        # Concaténation des mots pour la ligne
        line_words_txt = [w['text'] for w in line_data['words']]
        full_text += " ".join(line_words_txt) + "\n"
        
        current_block = block
        current_para = para
        
        # SAUVEGARDE IMAGES DE SEGMENTATION (CROP)
        if seg_dir:
            line_counter += 1
            line_folder_name = f"Line_{line_counter:03d}"
            line_dir = os.path.join(seg_dir, line_folder_name)
            os.makedirs(line_dir, exist_ok=True)
            
            # Crop Ligne
            ly1, ly2 = max(0, l_bbox[1]), min(h_img, l_bbox[3])
            lx1, lx2 = max(0, l_bbox[0]), min(w_img, l_bbox[2])
            if ly2 > ly1 and lx2 > lx1:
                line_img = img[ly1:ly2, lx1:lx2]
                cv2.imwrite(os.path.join(line_dir, "line_full.png"), line_img)
            
            # Parcours Mots
            for w_idx, word in enumerate(line_data['words']):
                word_folder_name = f"Word_{w_idx+1:03d}_{word['text']}"
                safe_word_name = "".join([c for c in word_folder_name if c.isalnum() or c in (' ', '_', '-')])
                word_dir = os.path.join(line_dir, safe_word_name)
                os.makedirs(word_dir, exist_ok=True)
                
                # Crop Mot
                wx1, wy1, wx2, wy2 = word['box']
                wy1, wy2 = max(0, wy1), min(h_img, wy2)
                wx1, wx2 = max(0, wx1), min(w_img, wx2)
                
                if wy2 > wy1 and wx2 > wx1:
                    word_crop = img[wy1:wy2, wx1:wx2]
                    cv2.imwrite(os.path.join(word_dir, "word_full.png"), word_crop)
                
                # Sauvegarde Caractères
                for c_idx, char in enumerate(word['chars']):
                    c_txt = char['text']
                    cx1, cy1, cx2, cy2 = char['box']
                    
                    cy1, cy2 = max(0, cy1), min(h_img, cy2)
                    cx1, cx2 = max(0, cx1), min(w_img, cx2)
                    
                    if cy2 > cy1 and cx2 > cx1:
                        char_crop = img[cy1:cy2, cx1:cx2]
                        safe_char = c_txt if c_txt.isalnum() else f"Ascii{ord(c_txt)}"
                        cv2.imwrite(os.path.join(word_dir, f"Char_{c_idx+1:03d}_{safe_char}.png"), char_crop)

    # ---------------------------------------------------------
    # 4. ANALYSE GÉOMÉTRIQUE ET RAPPORT
    # ---------------------------------------------------------
    def analyse_geometrie(img_input):
        gray = cv2.cvtColor(img_input, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        # 1. Estimation Orientation (OSD Tesseract)
        osd_rotate = 0
        osd_conf = 0.0
        try:
            osd = pytesseract.image_to_osd(img_input)
            # Format: "Page number: 0\nOrientation in degrees: 0\nRotate: 0\nOrientation confidence: 2.50\nScript: Latin\nScript confidence: 2.00"
            for line in osd.split('\n'):
                if 'Rotate' in line:
                    osd_rotate = int(line.split(':')[1].strip())
                if 'Orientation confidence' in line:
                    osd_conf = float(line.split(':')[1].strip())
        except:
            pass

        # 2. Estimation Inclinaison Fine (Skew) et Bounding Box Contenu
        thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
        coords = np.column_stack(np.where(thresh > 0))
        
        skew_angle = 0.0
        content_ar = 0.0
        margins = {'top': 0, 'bottom': 0, 'left': 0, 'right': 0}
        
        if len(coords) > 0:
            # Skew
            rect = cv2.minAreaRect(coords)
            angle = rect[-1]
            if angle < -45:
                angle = -(90 + angle)
            else:
                angle = -angle
            skew_angle = angle
            
            # Marges et Ratio
            y_min, x_min = np.min(coords, axis=0)
            y_max, x_max = np.max(coords, axis=0)
            
            # coords est (row, col) -> (y, x)
            # height du bloc texte = y_max - y_min
            # width du bloc texte = x_max - x_min
            
            h_c = y_max - y_min
            w_c = x_max - x_min
            
            content_ar = w_c / h_c if h_c > 0 else 0
            
            # Marges en % par rapport à la taille image
            margins['top'] = (y_min / h) * 100
            margins['bottom'] = ((h - y_max) / h) * 100
            margins['left'] = (x_min / w) * 100
            margins['right'] = ((w - x_max) / w) * 100

        # 3. Densité
        total_pixels = h * w
        text_pixels = cv2.countNonZero(thresh)
        density = (text_pixels / total_pixels) * 100
        
        # 4. Netteté (Variance du Laplacian)
        # Score empirique : < 100 = Flou, 100-500 = Moyen, > 500 = Très Net (dépend de la résolution)
        sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
        if sharpness < 100:
            sharp_desc = "Floue (Faible)"
        elif sharpness < 500:
            sharp_desc = "Correcte"
        else:
            sharp_desc = "Très Nette (Élevée)"

        rapport = "\n\n" + "="*50 + "\n"
        rapport += "   ANALYSE GÉOMÉTRIQUE & QUALITÉ DU DOCUMENT   \n"
        rapport += "="*50 + "\n"
        rapport += f"[Qualité Image]\n"
        rapport += f" - Score de Netteté    : {sharpness:.1f} ({sharp_desc})\n"
        rapport += f" - Densité de contenu  : {density:.2f} % (Zone occupée par encre)\n"
        rapport += f"\n[Géométrie Globale]\n"
        rapport += f" - Inclinaison (Skew)  : {skew_angle:.2f} degrés\n"
        rapport += f" - Orientation (OSD)   : {osd_rotate}° (Confiance: {osd_conf:.2f})\n"
        rapport += f" - Ratio Aspect Texte  : {content_ar:.2f} (Largeur/Hauteur)\n"
        rapport += f"\n[Marges détectées (% image)]\n"
        rapport += f" - Haut: {margins['top']:.1f}% | Bas: {margins['bottom']:.1f}%\n"
        rapport += f" - Gauche: {margins['left']:.1f}% | Droite: {margins['right']:.1f}%\n"
        rapport += "="*50 + "\n"
        
        return rapport

    geo_report = analyse_geometrie(img)
    full_text += geo_report

    return full_text.strip(), vis_lines, vis_words, vis_chars

if __name__ == "__main__":
    print("Module OCR Hiérarchique chargé.")

