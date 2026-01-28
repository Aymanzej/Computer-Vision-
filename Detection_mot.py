import cv2
import os
import numpy as np
from outils import crop_rect

def find_words_in_lines(line_img):
    if line_img is None or line_img.size == 0:
        return []

    if len(line_img.shape) == 3:
        gray = cv2.cvtColor(line_img, cv2.COLOR_BGR2GRAY)
    else:
        gray = line_img

    canny = cv2.Canny(gray,50,150)

    # Création du noyau de dilatation et application
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (6, 3))
    words_mask = cv2.morphologyEx(canny, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(words_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    word_rects = []
    line_h, line_w = gray.shape

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        
        if cv2.contourArea(cnt) > 20 and h > (line_h * 0.2): 
            word_rects.append((x, y, w, h))
    
    word_rects.sort(key=lambda b: b[0])
    return word_rects


def find_word(input_folder, output_folder, target_dir_word_noDraw, dico):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    all_word_rects = {}

    for filename in os.listdir(input_folder):
        img_path = os.path.join(input_folder, filename)
        img = cv2.imread(img_path)
        if img is None:
            continue
        
        name_only = os.path.splitext(filename)[0]
        image_output_dir = os.path.join(output_folder, name_only)
        image_noDraw_dir = os.path.join(target_dir_word_noDraw, name_only)
        if not os.path.exists(image_output_dir):
            os.makedirs(image_output_dir)
        if not os.path.exists(image_noDraw_dir):
            os.makedirs(image_noDraw_dir)

        if filename in dico:
            for i, line_box in enumerate(dico[filename]):
                all_word_rects[f"{name_only}_line_{i}.jpg"] = []

                line_roi = crop_rect(img, line_box)
                if line_roi is None or line_roi.size == 0:
                    continue

                word_rects = find_words_in_lines(line_roi)
                
                for (x, y, w, h) in word_rects:
                    # AGRANDISSEMENT DIRECT SUR LES POINTS pour ne pas manger les mots
                    w += 2
                    h += 2
                    x -= 2
                    y -= 2
                    all_word_rects[f"{name_only}_line_{i}.jpg"].append((x, y, w, h))
                
                line_viz = line_roi.copy()
                for (x, y, w, h) in all_word_rects[f"{name_only}_line_{i}.jpg"]:
                    cv2.rectangle(line_viz, (x, y), (x + w, y + h), (0, 255, 0), 1)
                
                save_path = os.path.join(image_output_dir, f"{name_only}_line_{i}.jpg")
                save_path_noDraw = os.path.join(image_noDraw_dir, f"{name_only}_line_{i}.jpg")
                cv2.imwrite(save_path, line_viz)
                cv2.imwrite(save_path_noDraw, line_roi)
                
    return all_word_rects
