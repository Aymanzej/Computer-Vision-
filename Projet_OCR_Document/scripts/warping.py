import cv2
import numpy as np
import matplotlib.pyplot as plt

def ordonner_points(pts):
    """
    Ordonne les coordonnées des 4 coins dans l'ordre :
    haut-gauche, haut-droit, bas-droit, bas-gauche.
    """
    rect = np.zeros((4, 2), dtype="float32")

    # La somme des coordonnées : le plus petit est haut-gauche, le plus grand est bas-droit
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    # La différence des coordonnées : le plus petit est haut-droit, le plus grand est bas-gauche
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]

    return rect

def transformation_perspective(image, pts):
    """
    Applique la transformation de perspective pour obtenir une vue de dessus.
    """
    rect = ordonner_points(pts)
    (tl, tr, br, bl) = rect

    # Calcul de la largeur de la nouvelle image
    widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    maxWidth = max(int(widthA), int(widthB))

    # Calcul de la hauteur de la nouvelle image
    heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    maxHeight = max(int(heightA), int(heightB))

    # Points de destination pour la vue de dessus
    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]], dtype="float32")

    # Calcul de la matrice de transformation et application
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))

    return warped, M

def redresser_document(image_path, output_path=None, return_details=False):
    """
    Détecte le document dans l'image et applique le redressement.
    Si return_details=True, renvoie (warped, M, screenCnt).
    Sinon, renvoie warped.
    """
    # 1. Chargement et prétraitement
    image = cv2.imread(image_path)
    if image is None:
        print(f"Erreur: Impossible de charger l'image {image_path}")
        return None if not return_details else (None, None, None)
        
    ratio = image.shape[0] / 500.0
    orig = image.copy()
    image_resized = cv2.resize(image, (int(image.shape[1] / ratio), 500))

    gray = cv2.cvtColor(image_resized, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(gray, 75, 200)

    # 2. Détection des contours
    cnts = cv2.findContours(edged.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cnts = cnts[0] if len(cnts) == 2 else cnts[1]
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:5]

    screenCnt = None

    # 3. Recherche du contour à 4 coins
    for c in cnts:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)

        if len(approx) == 4:
            screenCnt = approx
            break

    if screenCnt is None:
        # Fallback : Si aucun quadrilatère parfait n'est trouvé, prendre le plus grand contour
        if len(cnts) > 0:
            c = cnts[0]
            rect = cv2.minAreaRect(c)
            box = cv2.boxPoints(rect)
            box = np.int32(box)
            screenCnt = box
            print("Info: Utilisation du plus grand contour détecté (approximation).")
        else:
            print("Erreur: Aucun contour de document trouvé.")
            return None if not return_details else (None, None, None)

    # 4. Application de la transformation
    # Note: transformation_perspective now returns (warped, M)
    warped, M = transformation_perspective(orig, screenCnt.reshape(4, 2) * ratio)
    
    # Conversion en niveaux de gris pour l'OCR (optionnel ici, mais utile pour la suite)
    # warped = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)

    # Sauvegarde ou affichage
    if output_path:
        cv2.imwrite(output_path, warped)
        print(f"Image redressée sauvegardée vers : {output_path}")

    if return_details:
        return warped, M, screenCnt
    return warped

if __name__ == "__main__":
    # Test rapide si exécuté directement (nécessite une image 'test.jpg' dans images_entree/ si on voulait tester)
    print("Module warping chargé.")
