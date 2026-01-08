import os
import cv2
import numpy as np
import pytesseract
from pytesseract import Output
import math
import re
import unicodedata

def remove_accents(input_str):
    if not isinstance(input_str, str): return str(input_str)
    nfkd_form = unicodedata.normalize('NFKD', input_str)
    return "".join([c for c in nfkd_form if not unicodedata.combining(c)])

# Configuration Tesseract
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
TESSDATA_PREFIX = r'C:\Program Files\Tesseract-OCR\tessdata'
os.environ['TESSDATA_PREFIX'] = TESSDATA_PREFIX

def check_lang_available(lang_request='fra+eng'):
    try:
        available = pytesseract.get_languages(config='')
        if not available: return 'eng'
    except: return 'eng'
    requested = lang_request.split('+')
    valid = [l for l in requested if l in available]
    return "+".join(valid) if valid else 'eng'

# --- Metrics Tools ---
def calculate_sharpness(img):
    return cv2.Laplacian(img, cv2.CV_64F).var()

def calculate_entropy(img):
    hist = cv2.calcHist([img], [0], None, [256], [0, 256])
    hist = hist.ravel() / hist.sum()
    logs = np.log2(hist + 0.00001)
    entropy = -1 * (hist * logs).sum()
    return entropy

# --- Algorithme Split and Merge ---
def homogeneity_criterion(roi, threshold=10):
    mean, std = cv2.meanStdDev(roi)
    return std[0][0] < threshold

def count_interest_points(roi):
    fast = cv2.FastFeatureDetector_create(threshold=20)
    kp = fast.detect(roi, None)
    return kp

def split_image(img_gray, x, y, w, h, min_size=32, std_thresh=15, active_blocks=None):
    if active_blocks is None: active_blocks = []
    roi = img_gray[y:y+h, x:x+w]
    if roi.size == 0: return

    is_homogeneous = homogeneity_criterion(roi, std_thresh)
    
    if w <= min_size or h <= min_size or is_homogeneous:
        if not is_homogeneous:
            kp = count_interest_points(roi)
            density = len(kp) / (w * h)
            if density > 0.0005: 
                active_blocks.append({'rect': (x, y, w, h), 'kp': kp})
        return

    half_w, half_h = w // 2, h // 2
    split_image(img_gray, x, y, half_w, half_h, min_size, std_thresh, active_blocks)
    split_image(img_gray, x + half_w, y, w - half_w, half_h, min_size, std_thresh, active_blocks)
    split_image(img_gray, x, y + half_h, half_w, h - half_h, min_size, std_thresh, active_blocks)
    split_image(img_gray, x + half_w, y + half_h, w - half_w, h - half_h, min_size, std_thresh, active_blocks)

def merge_regions(img_shape, active_blocks):
    mask = np.zeros(img_shape, dtype=np.uint8)
    for block in active_blocks:
        x, y, w, h = block['rect']
        cv2.rectangle(mask, (x, y), (x+w, y+h), 255, -1)
    
    # Kernel élargi pour attraper les grands titres espacés
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (60, 30))
    mask = cv2.dilate(mask, kernel, iterations=3)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    regions = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if w * h > 300: 
            regions.append((x, y, w, h))
    return regions, active_blocks

def traiter_ocr_hierarchique(image_path, output_dir=None, lang='fra+eng', geo_metadata=None):
    img = cv2.imread(image_path)
    if img is None: return "Erreur lecture", None, None, None, None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h_img, w_img = gray.shape

    # Metrics
    sharpness_val = calculate_sharpness(gray)
    entropy_val = calculate_entropy(gray)

    vis_blocks = img.copy()
    vis_lines = img.copy()
    vis_words = img.copy()
    vis_points = img.copy() 

    seg_dir = None
    if output_dir:
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        seg_dir = os.path.join(output_dir, f"{base_name}_segments")
        os.makedirs(seg_dir, exist_ok=True)

    lang = check_lang_available(lang)

    print("   [OCR] Segmentation par Blocs (Split & Merge amélioré)...")
    active_blocks = []
    split_image(gray, 0, 0, w_img, h_img, min_size=32, std_thresh=20, active_blocks=active_blocks)
    regions, raw_blocks = merge_regions(gray.shape, active_blocks)
    
    for blk in raw_blocks:
        bx, by, bw, bh = blk['rect']
        kps = blk['kp']
        for kp in kps[:5]: 
            pt = (int(bx + kp.pt[0]), int(by + kp.pt[1]))
            cv2.circle(vis_points, pt, 2, (0, 255, 255), -1)

    regions.sort(key=lambda r: (r[1], r[0])) 

    # 2. OCR Reconstruction Hiérarchique
    full_text = ""
    total_words = 0
    total_lines = 0
    
    print("   [OCR] Reconstruction (Padding & Large Fonts Support)...")

    # Image reconstruction Digital Twin (Texte sur fond blanc)
    vis_reconstruct = np.ones((h_img, w_img, 3), dtype=np.uint8) * 255

    prev_region_bottom = 0

    for r_idx, (rx, ry, rw, rh) in enumerate(regions):
        cv2.rectangle(vis_blocks, (rx, ry), (rx+rw, ry+rh), (0, 0, 255), 2)
        
        # Filtre anti-chevauchement
        if r_idx > 0 and ry < prev_region_bottom - 20:
             continue 
        
        # Saut de Bloc (Grand Espace Vertical) -> \n
        if full_text and (ry - prev_region_bottom) > 40:
            full_text += "\n" 
        
        # Ajout de Padding autour de la région pour ne pas couper les gros caractères
        pad = 10
        rx_pad = max(0, rx - pad)
        ry_pad = max(0, ry - pad)
        rw_pad = min(w_img - rx_pad, rw + 2*pad)
        rh_pad = min(h_img - ry_pad, rh + 2*pad)
        
        roi = img[ry_pad:ry_pad+rh_pad, rx_pad:rx_pad+rw_pad]
        
        # OCR sur ROI paddée (Sans Upscaling)
        data = pytesseract.image_to_data(roi, output_type=Output.DICT, lang=lang, config='--oem 3 --psm 6')
        n_boxes = len(data['text'])
        
        lines_map = {} 
        
        for i in range(n_boxes):
            txt = data['text'][i].strip()
            conf = int(data['conf'][i])
            w_box = data['width'][i]
            h_box = data['height'][i]
            
            # Filtre Bruit: on garde si conf > 30 OU si c'est gros (hauteur > 20px) car titres parfois mal notés
            if txt and (conf > 30 or h_box > 20):
                local_line_id = data['line_num'][i]
                
                lx, ly, lw, lh = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
                # Coordonnées globales (attention padding)
                gx = rx_pad + lx
                gy = ry_pad + ly
                
                word_obj = {'text': txt, 'box': [gx, gy, gx+lw, gy+lh], 'h': lh}
                
                if local_line_id not in lines_map: lines_map[local_line_id] = []
                lines_map[local_line_id].append(word_obj)
                
                cv2.rectangle(vis_words, (gx, gy), (gx+lw, gy+lh), (0, 255, 0), 2)
                
                # --- Twin Digital Reconstruction ---
                font_scale = h_box / 30.0
                if font_scale < 0.3: font_scale = 0.3
                
                # Sanitize text for cv2.putText to avoid encoding issues with accents
                sanitized_txt = remove_accents(txt)

                # Couleur Texte (Noir)
                cv2.putText(vis_reconstruct, sanitized_txt, (gx, gy + int(lh*0.8)), 
                            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 1, cv2.LINE_AA)

                total_words += 1

        sorted_lines_objs = []
        for lid, words in lines_map.items():
            words.sort(key=lambda w: w['box'][0]) 
            avg_y = sum([w['box'][1] for w in words]) / len(words)
            max_h = max([w['h'] for w in words])
            sorted_lines_objs.append({'y': avg_y, 'words': words, 'max_h': max_h})
            
        sorted_lines_objs.sort(key=lambda l: l['y'])
        
        # Médiane hauteur de ligne du bloc (pour repérer les titres)
        if sorted_lines_objs:
             median_h_block = np.median([l['max_h'] for l in sorted_lines_objs])
        else:
             median_h_block = 20 # Init
             
        for line_obj in sorted_lines_objs:
            words = line_obj['words']
            total_lines += 1
            max_h = line_obj['max_h']
            
            lx1 = min(w['box'][0] for w in words)
            ly1 = min(w['box'][1] for w in words)
            lx2 = max(w['box'][2] for w in words)
            ly2 = max(w['box'][3] for w in words)
            
            # Titres en Rouge, Texte normal en Bleu
            color = (0, 0, 255) if max_h > median_h_block * 1.5 else (255, 0, 0)
            cv2.rectangle(vis_lines, (lx1, ly1), (lx2, ly2), color, 2)
            
            line_str = " ".join([w['text'] for w in words])
            full_text += line_str + "\n"
        
        prev_region_bottom = ry + rh

    # 3. REPORT
    report = "\n\n" + "#"*60 + "\n"
    report += "   RAPPORT D'EXPERTISE EN IMAGERIE NUMÉRIQUE & OCR   \n"
    report += "#"*60 + "\n\n"
    report += "## 1. PIPELINE DE VISION PAR ORDINATEUR\n"
    report += "   - **Enhancement**: Bilateral Filtering (Noise removal + Edge preserving).\n"
    report += "   - **Deskewing**: Probabilistic Hough Transform (Text Line Alignment).\n"
    report += "   - **Segmentation**: Adaptive Split & Merge (Quadtree) + ROI Padding (Large Fonts Preservation).\n"
    report += "   - **OCR Engine**: Tesseract LTSM (PSM 6: Uniform Block) avec Robust Padding.\n"
    report += "   - **Digital Twin**: Reconstruction visuelle du document (Layout Preservation).\n\n"
    report += "   - **Output**: Reconstruction Structurelle avec Respect des Espacements (Blocs).\n\n"
    report += "## 2. MÉTRIQUES ET QUALITÉ\n"
    skew_deg = geo_metadata.get('angle_detecte', 0) if geo_metadata else 0
    report += f"   - **Skew Détecté**       : {skew_deg:.2f}°\n"
    report += f"   - **Netteté (Laplacian)**: {sharpness_val:.2f}\n"
    report += f"   - **Entropie Image**     : {entropy_val:.2f}\n"
    report += f"   - **Mots Extraits**      : {total_words}\n"
    report += "#"*60 + "\n"
    
    full_text += report
    
    metrics = {
        'skew': skew_deg,
        'sharpness': sharpness_val,
        'entropy': entropy_val,
        'word_count': total_words,
        'lines_count': total_lines,
        'regions_count': len(regions)
    }

    return full_text.strip(), vis_lines, vis_words, vis_points, vis_blocks, vis_reconstruct, metrics
