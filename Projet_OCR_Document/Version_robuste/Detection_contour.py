import cv2
import numpy as np
import os
import matplotlib.pyplot as plt


def sobel_edges(img_gray, ksize=3):
    """
    Applique la détection de contours de Sobel.
    
    :param img_gray: image en niveaux de gris
    :param ksize: taille du noyau Sobel (impair : 1,3,5...)
    :return: image des contours (module du gradient)
    """

    # Gradient selon x et y
    grad_x = cv2.Sobel(img_gray, cv2.CV_64F, 1, 0, ksize=ksize)
    grad_y = cv2.Sobel(img_gray, cv2.CV_64F, 0, 1, ksize=ksize)

    # Module du gradient
    magnitude = np.sqrt(grad_x**2 + grad_y**2)

    # Normalisation pour affichage
    magnitude = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)
    
    return magnitude.astype(np.uint8)

path = r'C:\Users\loicd\Desktop\Computer-Vision-\Projet_OCR_Document\Version_robuste\Traitement_Step\homographie'
output_folder = os.path.join(path, 'Sobel_contour')

# Création du dossier de sortie s'il n'existe pas
os.makedirs(output_folder, exist_ok=True)

# Parcours de toutes les images du dossier
for filename in os.listdir(path):
    image_path = os.path.join(path, filename)

    # On ignore le dossier de sortie
    if os.path.isdir(image_path):
        continue

    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    edges = sobel_edges(img, ksize=5)

    # Sauvegarde
    out_path = os.path.join(output_folder, f"sobel_{filename}")
    cv2.imwrite(out_path, edges)

# Affichage d'une image exemple
example_path = os.path.join(path, os.listdir(path)[0])
img_example = cv2.imread(example_path, cv2.IMREAD_GRAYSCALE)
edges_example = sobel_edges(img_example, ksize=3)

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.title("Image en niveaux de gris")
plt.imshow(img_example, cmap="gray")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.title("Contours Sobel")
plt.imshow(edges_example, cmap="gray")
plt.axis("off")

plt.tight_layout()
plt.show()
