import numpy as np
import cv2
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d

class TextLineDetector:
    """
    Détection de lignes de texte dans un document
    Basé sur 'Rectification and 3D Reconstruction of Curved Document Images'
    (Tian & Narasimhan, CVPR 2011)
    """

    def __init__(self, img_path):
        """Initialise avec le chemin de l'image"""
        self.img = cv2.imread(img_path, 0)
        if self.img is None:
            raise ValueError(f"Impossible de charger l'image: {img_path}")

        self.img_color = cv2.imread(img_path)
        self.h, self.w = self.img.shape

        self.scale_level = None
        self.img_scaled = None
        self.text_lines = []

        print(f"Image chargée: {self.img.shape}")

    # ========================================
    # DÉTECTION DE L'ÉCHELLE CARACTÉRISTIQUE
    # ========================================

    def compute_mgm(self, img):
        """Calcule la magnitude moyenne du gradient"""
        img_f = img.astype(np.float32)
        gx = cv2.Sobel(img_f, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(img_f, cv2.CV_32F, 0, 1, ksize=3)
        magnitude = np.sqrt(gx**2 + gy**2)
        return np.mean(magnitude)

    def find_characteristic_scale(self):
        """Trouve l'échelle caractéristique via détection du pic MGM"""
        print("\n=== Recherche de l'échelle caractéristique ===")

        mgms = []
        scales = []

        current_img = self.img.copy()
        for level in range(6):
            mgm = self.compute_mgm(current_img)
            mgms.append(mgm)
            scales.append(2**level)

            h, w = current_img.shape
            if h < 50 or w < 50:
                break
            current_img = cv2.resize(current_img, (w//2, h//2))

        # Trouve le pic (maximum MGM)
        peak_idx = np.argmax(mgms)
        self.scale_level = peak_idx

        # Réduit à l'échelle caractéristique
        self.img_scaled = self.img.copy()
        for _ in range(self.scale_level):
            self.img_scaled = cv2.resize(self.img_scaled,
                                         (self.img_scaled.shape[1]//2,
                                          self.img_scaled.shape[0]//2))

        print(f"Échelle caractéristique: niveau {peak_idx}, facteur {2**peak_idx}")
        print(f"Valeurs MGM: {mgms}")
        print(f"Taille image redimensionnée: {self.img_scaled.shape}")

        return self.scale_level

    # ========================================
    # TRAÇAGE DES LIGNES DE TEXTE
    # ========================================

    def normalized_correlation(self, patch1, patch2):
        """Corrélation normalisée pour mesure d'auto-similarité"""
        if patch1.shape != patch2.shape:
            return -1

        p1 = patch1.astype(np.float32).flatten()
        p2 = patch2.astype(np.float32).flatten()

        mean1, mean2 = np.mean(p1), np.mean(p2)
        p1_c = p1 - mean1
        p2_c = p2 - mean2

        num = np.dot(p1_c, p2_c)
        denom = np.sqrt(np.sum(p1_c**2) * np.sum(p2_c**2))

        return num / denom if denom > 0 else -1

    def is_text_line(self, line, white_threshold=0.80):
        """
        Filtre les lignes qui sont à plus de 80% sur du blanc
        white_threshold = 0.80 -> on supprime si 80% de blanc
        """
        if len(line) < 5:
            return False

        white_count = 0
        total_count = 0

        for i in range(len(line) - 1):
            x1, y1 = line[i]
            x2, y2 = line[i + 1]

            rr, cc = self.bresenham_line(x1, y1, x2, y2)

            for x, y in zip(rr, cc):
                if 0 <= y < self.img_scaled.shape[0] and 0 <= x < self.img_scaled.shape[1]:
                    total_count += 1
                    if self.img_scaled[y, x] > 240:  # pixel blanc
                        white_count += 1

        if total_count == 0:
            return False

        # Si plus de 80% de pixels sont blancs -> ligne rejetée
        return (white_count / total_count) < white_threshold

    def bresenham_line(self, x0, y0, x1, y1):
        """Retourne les points d'une ligne entre (x0,y0) et (x1,y1)"""
        x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
        points = []

        dx = abs(x1 - x0)
        dy = -abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx + dy

        while True:
            points.append((x0, y0))
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x0 += sx
            if e2 <= dx:
                err += dx
                y0 += sy

        rr = [p[0] for p in points]
        cc = [p[1] for p in points]
        return rr, cc

    def extract_patch(self, img, center, size):
        """Extrait un patch avec gestion des bords"""
        x, y = int(center[0]), int(center[1])
        half = size // 2

        x1, y1 = x - half, y - half
        x2, y2 = x1 + size, y1 + size

        pad_l = max(0, -x1)
        pad_t = max(0, -y1)
        pad_r = max(0, x2 - img.shape[1])
        pad_b = max(0, y2 - img.shape[0])

        if any([pad_l, pad_t, pad_r, pad_b]):
            img_pad = cv2.copyMakeBorder(img, pad_t, pad_b, pad_l, pad_r,
                                         cv2.BORDER_REPLICATE)
            x1, y1 = x1 + pad_l, y1 + pad_t
            x2, y2 = x2 + pad_l, y2 + pad_t
        else:
            img_pad = img

        return img_pad[y1:y2, x1:x2]

    def trace_line(self, img, start, patch_size, step, num_angles=28,
                   corr_thresh=0.05, max_angle=15, valid_threshold=240):
        """Trace une ligne de texte en utilisant l'auto-similarité"""
        h, w = img.shape
        x0, y0 = start

        patch0 = self.extract_patch(img, (x0, y0), patch_size)

        # Trace vers la droite
        line_r = [(x0, y0)]
        x, y = x0, y0
        prev_angle = 0
        no_progress_count = 0

        for iteration in range(2000):
            if x >= w - step:
                break

            best_score = -np.inf
            best_pos = None

            angles = np.linspace(-max_angle, max_angle, num_angles)

            for angle_deg in angles:
                angle_rad = np.radians(angle_deg)
                dx = step * np.cos(angle_rad)
                dy = step * np.sin(angle_rad)

                new_x, new_y = int(x + dx), int(y + dy)

                if not (0 <= new_x < w and 0 <= new_y < h):
                    continue

                patch_new = self.extract_patch(img, (new_x, new_y), patch_size)

                if np.mean(patch_new) >= valid_threshold:
                    continue

                corr = self.normalized_correlation(patch0, patch_new)
                score = corr - 0.01 * abs(angle_rad - prev_angle)

                if score > best_score:
                    best_score = score
                    best_pos = (new_x, new_y)
                    prev_angle = angle_rad

            if best_pos is None:
                no_progress_count += 1
                if no_progress_count > 5:
                    break
                continue

            if best_score < corr_thresh:
                break

            x, y = best_pos
            patch0 = self.extract_patch(img, (x, y), patch_size)
            line_r.append((x, y))
            no_progress_count = 0

        # Trace vers la gauche
        line_l = []
        x, y = x0, y0
        patch0 = self.extract_patch(img, (x0, y0), patch_size)
        prev_angle = 0
        no_progress_count = 0

        for iteration in range(2000):
            if x <= step:
                break

            best_score = -np.inf
            best_pos = None

            angles = np.linspace(180 - max_angle, 180 + max_angle, num_angles)

            for angle_deg in angles:
                angle_rad = np.radians(angle_deg)
                dx = step * np.cos(angle_rad)
                dy = step * np.sin(angle_rad)

                new_x, new_y = int(x + dx), int(y + dy)

                if not (0 <= new_x < w and 0 <= new_y < h):
                    continue

                patch_new = self.extract_patch(img, (new_x, new_y), patch_size)

                if np.mean(patch_new) >= valid_threshold:
                    continue

                corr = self.normalized_correlation(patch0, patch_new)
                score = corr - 0.02 * abs(angle_rad - prev_angle)

                if score > best_score:
                    best_score = score
                    best_pos = (new_x, new_y)
                    prev_angle = angle_rad

            if best_pos is None:
                no_progress_count += 1
                if no_progress_count > 5:
                    break
                continue

            if best_score < corr_thresh:
                no_progress_count += 1
                if no_progress_count > 5:
                    break
                continue

            x, y = best_pos
            patch0 = self.extract_patch(img, (x, y), patch_size)
            line_l.append((x, y))
            no_progress_count = 0

        line_l.reverse()
        return line_l + line_r

    def trace_seed_lines(self):
        """Trace les lignes initiales depuis des points aléatoires"""
        print("\n=== Traçage des lignes initiales ===")

        img = self.img_scaled
        h, w = img.shape

        print(f"Stats image: moyenne={np.mean(img):.1f}, std={np.std(img):.1f}, min={np.min(img)}, max={np.max(img)}")

        # Paramètres adaptatifs
        patch_size = int(3 * self.scale_level + 1)
        patch_size |= 1
        step = max(2, patch_size // 2)
        corr_thresh = 0.02

        img_mean = np.mean(img)
        img_std = np.std(img)
        valid_threshold = img_mean + 0.3 * img_std
        print(f"\nTaille patch: {patch_size}, Pas: {step}, Seuil corrélation: {corr_thresh}")
        print(f"Seuil patch valide: {valid_threshold:.1f}")

        # Échantillonnage dense sur toute la hauteur
        num_samples = max(70, h // 2)
        y_positions = np.linspace(1, h - 2, num_samples).astype(int)
        x_positions = np.linspace(0, w - 1, 40).astype(int)

        seed_lines = []
        min_length = max(5, w // 12)

        attempts = 0
        valid_starts = 0

        print(f"\nÉchantillonnage {len(y_positions)} positions verticales × {len(x_positions)} positions horizontales")

        for y in y_positions:
            for x in x_positions:
                attempts += 1

                test_patch = self.extract_patch(img, (x, y), patch_size)
                patch_mean = np.mean(test_patch)
                if patch_mean >= valid_threshold:
                    continue

                valid_starts += 1

                line = self.trace_line(img, (x, y), patch_size, step,
                                      num_angles=15, corr_thresh=corr_thresh,
                                      max_angle=35, valid_threshold=valid_threshold)

                if len(line) >= min_length:
                    seed_lines.append(line)

                if len(seed_lines) > 0 and len(seed_lines) % 25 == 0:
                    print(f"  Progression: {attempts}/{len(y_positions)*len(x_positions)} tentatives, "
                          f"{valid_starts} départs valides, {len(seed_lines)} lignes trouvées")

        print(f"\n{len(seed_lines)} lignes initiales trouvées sur {attempts} tentatives ({valid_starts} départs valides)")

        return seed_lines

    def smooth_line(self, line, window=11):
        """Lisse les coordonnées d'une ligne"""
        if len(line) < window:
            return line

        xs = np.array([p[0] for p in line])
        ys = np.array([p[1] for p in line])

        xs_smooth = uniform_filter1d(xs, size=window, mode='nearest')
        ys_smooth = uniform_filter1d(ys, size=window, mode='nearest')

        return [(int(x), int(y)) for x, y in zip(xs_smooth, ys_smooth)]

    def detect_text_lines(self):
        """Pipeline complet de détection des lignes de texte"""
        # Trouve l'échelle
        self.find_characteristic_scale()

        # Trace les lignes initiales
        seed_lines = self.trace_seed_lines()

        if len(seed_lines) < 2:
            print("\n⚠ Très peu de lignes trouvées!")
            return []

        # Lisse les lignes
        print("\n=== Lissage des lignes ===")
        for i, line in enumerate(seed_lines):
            if len(line) > 11:
                seed_lines[i] = self.smooth_line(line, window=min(11, len(line)//2))

        # filtrage des lignes sur fond blanc
        filtered_lines = []
        for line in seed_lines:
            if self.is_text_line(line, white_threshold=0.70):
                filtered_lines.append(line)

        # Redimensionne à l'image originale
        scale_factor = 2 ** self.scale_level
        self.text_lines = [[(int(x * scale_factor), int(y * scale_factor)) 
                           for x, y in line] for line in filtered_lines]

        print(f"\n✓ {len(self.text_lines)} lignes de texte détectées")

        return self.text_lines

    # ========================================
    # VISUALISATION
    # ========================================

    def visualize_lines(self):
        """Visualise les lignes détectées sur l'image"""
        if not self.text_lines:
            print("Aucune ligne à visualiser!")
            return

        # Crée une image avec les lignes
        vis = self.img_color.copy()

        # Dessine chaque ligne avec une couleur différente
        colors = plt.cm.rainbow(np.linspace(0, 1, len(self.text_lines)))

        for i, line in enumerate(self.text_lines):
            color = tuple((np.array(colors[i][:3]) * 255).astype(int).tolist())
            for j in range(len(line) - 1):
                pt1 = tuple(line[j])
                pt2 = tuple(line[j + 1])
                cv2.line(vis, pt1, pt2, color, 2)

        # Affiche
        plt.figure(figsize=(16, 10))
        plt.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        plt.title(f'Lignes de texte détectées ({len(self.text_lines)} lignes)',
                 fontsize=16, fontweight='bold')
        plt.axis('off')
        plt.tight_layout()
        plt.show()

        print(f"Visualisation de {len(self.text_lines)} lignes")


# ========================================
# UTILISATION PRINCIPALE
# ========================================

def detect_and_show_lines(img_path):
    """Fonction principale pour détecter et afficher les lignes"""

    print("="*60)
    print("DÉTECTION DES LIGNES DE TEXTE")
    print("="*60)

    detector = TextLineDetector(img_path)
    text_lines = detector.detect_text_lines()

    if not text_lines:
        print("ERREUR: Échec de la détection des lignes!")
        return None

    detector.visualize_lines()
    return text_lines


# Exemple d'utilisation
if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        img_path = sys.argv[1]
    else:
        img_path = r'C:\Users\loicd\Desktop\Computer-Vision-\Projet_OCR_Document\Version_robuste\Traitement_Step\homographie\clean_texte5.png'

    lines = detect_and_show_lines(img_path)
