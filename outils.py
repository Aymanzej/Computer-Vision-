import numpy as np
import cv2


def order_points(pts):
        # pts est un array de 4 points (x, y)
        rect = np.zeros((4, 2), dtype="float32")
        
        # Le point haut-gauche aura la somme (x+y) la plus petite
        # Le point bas-droite aura la somme la plus grande
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]
        rect[2] = pts[np.argmax(s)]
        
        # Le point haut-droite aura la différence (y-x) la plus petite (ou x-y la plus grande)
        # Le point bas-gauche aura la différence la plus grande
        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]
        rect[3] = pts[np.argmax(diff)]
        
        return rect

def shift_points_towards_center(pts, shift=5):
    """
    Déplace chaque point vers le centre du quadrilatère
    pts : array (4,2)
    shift : nombre de pixels
    """
    center = np.mean(pts, axis=0)
    shifted_pts = pts.copy()

    for i in range(4):
        direction = center - pts[i]
        norm = np.linalg.norm(direction)

        if norm > 0:
            direction = direction / norm
            shifted_pts[i] = pts[i] + direction * shift

    return shifted_pts

def crop_obb(image, box):

    # 1. Réordonner les points systématiquement
    src_pts = order_points(box.astype("float32"))

    # 2. Recalculer Largeur/Hauteur de manière cohérente avec le nouvel ordre
    # Distance entre haut-gauche et haut-droite
    width = int(np.linalg.norm(src_pts[0] - src_pts[1]))
    # Distance entre haut-gauche et bas-gauche
    height = int(np.linalg.norm(src_pts[0] - src_pts[3]))

    # 3. Points de destination fixes
    dst_pts = np.array([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1]], dtype="float32")

    # 4. Transformation
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(image, M, (width, height))

    return warped   


def crop_rect(image, rect):
    """
    Similaire à crop_obb mais pour des rectangles droits.
    rect : tuple ou liste (x, y, w, h)
    """
    if image is None:
        return None
        
    x, y, w, h = rect
    
    # Sécurité pour ne pas sortir des limites de l'image
    img_h, img_w = image.shape[:2]
    x_start = max(0, int(x))
    y_start = max(0, int(y))
    x_end = min(img_w, int(x + w))
    y_end = min(img_h, int(y + h))
    
    # Découpe directe (Slicing NumPy)
    # Rappel : l'accès se fait par [y, x] dans une image OpenCV
    warped = image[y_start:y_end, x_start:x_end]
    
    # On retourne None si la découpe est vide
    if warped.size == 0:
        return None
        
    return warped
                      
def resize_letter(img, size=(32, 32)):
    """
    Redimensionne l'image pour qu'elle remplisse exactement la taille cible,
    quitte à déformer le contenu (anamorphose).
    """
    if img is None or img.size == 0:
        # Retourne un carré noir vide en cas de problème
        return np.zeros((size[1], size[0]), dtype=np.uint8)

    # On force le redimensionnement aux dimensions exactes (32, 32)
    # L'ordre dans cv2.resize est (Largeur, Hauteur)
    resized = cv2.resize(img, (size[0], size[1]), interpolation=cv2.INTER_AREA)
    
    return resized