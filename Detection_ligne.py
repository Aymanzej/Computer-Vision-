import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
def find_line(input_folder, output_folder, k_w=40, k_h=1, max_area=5000, min_area=400):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    results_dict = {}

    for filename in os.listdir(input_folder):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            img = cv2.imread(os.path.join(input_folder, filename))
            if img is None:
                continue

            results_dict[filename] = []

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150)

            # ------------------------------
            # DÉTECTION DES CONTOURS (lettres)
            # ------------------------------
            contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

            output_img = img.copy()
            background_color = (255, 255, 255)

            rects = []
            # on englobe les contours trouvés avec des Bounding box
            for cnt in contours:
                x, y, w, h = cv2.boundingRect(cnt)
                rects.append((x, y, w, h))

            # Rectangles trop grands
            big_rects = [r for r in rects if r[2] * r[3] > max_area]

            def intersect(r1, r2):
                x1, y1, w1, h1 = r1
                x2, y2, w2, h2 = r2
                return not (
                    x1 > x2 + w2 or x2 > x1 + w1 or
                    y1 > y2 + h2 or y2 > y1 + h1
                )

            # Suppression des rectangles trop grands
            for bx, by, bw, bh in big_rects:
                cv2.rectangle(
                    output_img,
                    (bx, by),
                    (bx + bw, by + bh),
                    background_color,
                    -1
                )

            # ------------------------------
            # DÉTECTION DES LIGNES PAR DILATATION
            # ------------------------------
            gray2 = cv2.cvtColor(output_img, cv2.COLOR_BGR2GRAY)
            # pour chaque traitement on inverse les couleurs fond-texte car cv2 considère le texte
            # comme blanc et le fond noir mais pour une visualisation plus réel on va garder texte noir sur blanc
            _, bin_img = cv2.threshold(
                gray2, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
            )
 
            # Cr"ation du noyau (rectangle) de dilatation
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_w, k_h))
            dilated = cv2.dilate(bin_img, kernel, iterations=1)

            line_contours, _ = cv2.findContours(
                dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            # ------------------------------
            # RECTANGLES DES LIGNES (BLEUS) + FILTRE AREA MIN
            # ------------------------------
            for cnt in line_contours:
                x, y, w, h = cv2.boundingRect(cnt)

                if w * h < min_area:
                    continue

                # On stocke le rectangle droit (x, y, w, h)
                results_dict[filename].append([x, y, w, h])

                cv2.rectangle(
                    output_img,
                    (x, y),
                    (x + w, y + h),
                    (255, 0, 0),
                    2
                )

            cv2.imwrite(os.path.join(output_folder, filename), output_img)

    return results_dict
