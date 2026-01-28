import os
import cv2
import numpy as np
from outils import crop_rect, resize_letter

def find_letters_in_lines(word):
    if word is None or word.size == 0:
        return []

    if len(word.shape) == 3:
        gray = cv2.cvtColor(word, cv2.COLOR_BGR2GRAY)
    else:
        gray = word

    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # On filtre les contours trop grands car les lettres on une certaine taille
    word_rects = []
    for cnt in contours:
        if cv2.contourArea(cnt) > 7:
            x, y, w, h = cv2.boundingRect(cnt)
            word_rects.append((x, y, w, h))

    word_rects.sort(key=lambda b: b[0])
    return word_rects


def center_and_resize(img, size=64):
    """
    Centre l'image (lettre) dans un carré blanc de taille size x size
    et redimensionne la lettre en gardant le ratio.
    """

    if img is None or img.size == 0:
        return None

    h, w = img.shape

    # Sécurité
    if h == 0 or w == 0:
        return None

    scale = size / max(h, w)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    resized = cv2.resize(
        img,
        (new_w, new_h),
        interpolation=cv2.INTER_NEAREST
    )

    canvas = 255 * np.ones((size, size), dtype=np.uint8)

    x_offset = (size - new_w) // 2
    y_offset = (size - new_h) // 2

    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized

    return canvas



def find_letter(input_folder, output_folder, word_dico):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    for doc_name in os.listdir(input_folder):
        doc_path = os.path.join(input_folder, doc_name)

        if not os.path.isdir(doc_path):
            continue

        current_output_root = os.path.join(output_folder, doc_name)
        if not os.path.exists(current_output_root):
            os.makedirs(current_output_root)

        for filename in os.listdir(doc_path):
            img_path = os.path.join(doc_path, filename)
            line_img = cv2.imread(img_path)
            if line_img is None:
                continue

            line_id = os.path.splitext(filename)[0]

            if filename in word_dico:
                for i, word_box in enumerate(word_dico[filename]):

                    word_roi = crop_rect(line_img, word_box)
                    if word_roi is None or word_roi.size == 0:
                        continue

                    word_folder_name = f"{line_id}_word_{i}"
                    letters_output_dir = os.path.join(current_output_root, word_folder_name)

                    if not os.path.exists(letters_output_dir):
                        os.makedirs(letters_output_dir)

                    letter_rects = find_letters_in_lines(word_roi)

                    for j, (lx, ly, lw, lh) in enumerate(letter_rects):
                        letter_img = word_roi[ly:ly+lh, lx:lx+lw]

                        # ----------------------------
                        # UPSCALE x2
                        letter_img = cv2.resize(letter_img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

                        # ----------------------------
                        # GRIS
                        if len(letter_img.shape) == 3:
                            letter_gray = cv2.cvtColor(letter_img, cv2.COLOR_BGR2GRAY)
                        else:
                            letter_gray = letter_img

                        # ----------------------------
                        # BINARISATION OTSU (plus fiable)
                        _, letter_bin = cv2.threshold(letter_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

                        # ----------------------------
                        # NETTOYAGE MORPHOLOGIQUE
                        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 2))
                        letter_bin = cv2.morphologyEx(letter_bin, cv2.MORPH_OPEN, kernel, iterations=1)

                        # ----------------------------
                        # FORCER BLANC / NOIR (plus strict)
                        letter_bin[letter_bin != 255] = 0

                        # ----------------------------
                        # REDIMENSIONNEMENT 64x64
                        letter_final = center_and_resize(letter_bin, size=64)
                        if letter_final is None:
                            continue
                        if letter_final.size > 0:
                            # ❗ Changement ici : extension en .png
                            letter_filename = f"letter_{j:03d}.png"
                            letter_path = os.path.join(letters_output_dir, letter_filename)
                            cv2.imwrite(letter_path, letter_final)

    print("Traitement des lettres terminé.")
