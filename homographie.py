import tkinter as tk
from PIL import Image, ImageTk, ImageOps 
import cv2
import os
import numpy as np

import tkinter as tk
from PIL import Image, ImageTk, ImageOps
import numpy as np
import os

def get_manual_corners(img_path, max_display_size=(1200, 800)):
    """
    Ouvre une interface pour cliquer sur les 4 coins et renvoie leurs coordonnées.
    Retourne : np.array de forme (4, 2) ou None si annulé.
    """
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"L'image est introuvable : {img_path}")

    # --- 1. CHARGEMENT ET REDRESSEMENT ---
    pil_img = Image.open(img_path)
    pil_img = ImageOps.exif_transpose(pil_img) # Respecte l'orientation du téléphone
    
    orig_w, orig_h = pil_img.size
    
    # Calcul du ratio pour l'affichage
    scale = min(max_display_size[0] / orig_w, max_display_size[1] / orig_h, 1)
    display_w, display_h = int(orig_w * scale), int(orig_h * scale)
    display_img = pil_img.resize((display_w, display_h), Image.Resampling.LANCZOS)

    # --- 2. INTERFACE DE SÉLECTION ---
    root = tk.Tk()
    root.title("Cliquez sur les 4 coins (HG, HD, BD, BG)")
    
    points_reels = []

    def on_click(event):
        if len(points_reels) < 4:
            # Conversion coordonnée affichée -> coordonnée image réelle
            x_real = event.x / scale
            y_real = event.y / scale
            points_reels.append([x_real, y_real])
            
            # Dessin d'un repère visuel sur le canvas
            canvas.create_oval(event.x-4, event.y-4, event.x+4, event.y+4, 
                               fill="red", outline="white", width=2)
            
            if len(points_reels) == 4:
                root.after(300, root.destroy) # Ferme la fenêtre après le 4ème clic

    canvas = tk.Canvas(root, width=display_w, height=display_h, cursor="cross")
    canvas.pack()
    
    tk_img = ImageTk.PhotoImage(display_img)
    canvas.create_image(0, 0, anchor=tk.NW, image=tk_img)
    canvas.bind("<Button-1>", on_click)
    
    root.mainloop()

    # --- 3. RETOUR DES POINTS ---
    if len(points_reels) == 4:
        return np.array(points_reels, dtype="float32")
    else:
        print("Sélection incomplète.")
        return None

def compute_homography_DLT(points_src, points_dst):
    """
    Calcule l'homographie H telle que p' ~ H p
    points_src : array Nx2 (x, y)
    points_dst : array Nx2 (x', y')
    """

    assert points_src.shape == points_dst.shape
    N = points_src.shape[0]
    assert N >= 4, "Au moins 4 points sont nécessaires"

    A = []

    for i in range(N):
        x, y = points_src[i]
        xp, yp = points_dst[i]

        A.append([ x,  y,  1,  0,  0,  0, -x*xp, -y*xp, -xp])
        A.append([ 0,  0,  0,  x,  y,  1, -x*yp, -y*yp, -yp])

    A = np.array(A)

    # Résolution Ah = 0 par SVD
    U, S, Vt = np.linalg.svd(A)
    h = Vt[-1]            # vecteur singulier associé à la plus petite valeur singulière
    H = h.reshape((3, 3))

    return H / H[2, 2]    # normalisation (optionnelle)


def get_four_corners(contour):
    """
    Prend un contour OpenCV et retourne les 4 points extrêmes (coins).
    """
    # 1. Calcul du périmètre du contour
    # True indique que le contour est fermé
    peri = cv2.arcLength(contour, True)
    
    # 2. Approximation du contour
    # 0.02 * peri est la précision (plus c'est petit, plus c'est fidèle)
    # On cherche une forme qui a exactement 4 points
    approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
    
    # Si l'approximation a trouvé 4 points, on les retourne
    if len(approx) == 4:
        # On reshape pour avoir un tableau (4, 2)
        return approx.reshape(4, 2)
    
    # Si l'approximation échoue (ex: forme complexe), 
    # on utilise une méthode de secours : le rectangle englobant orienté
    else:
        print("L'approximation n'a pas trouvé 4 points, utilisation de la boîte englobante.")
        return None