import os
import cv2
import numpy as np
from skimage.feature import hog
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

"""Ce code permet à partir de notre dataset de crée les centroids des vecteurs HOG 
pour chaque classe (0,..,9,A,..,Z,a,..,z)"""
def load_images_from_folder(folder):
    imgs = []
    for f in os.listdir(folder):
        if f.lower().endswith(('.png', '.jpg', '.jpeg')):
            img = cv2.imread(os.path.join(folder, f), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            imgs.append(img)
    return imgs

def compute_hog_features(img):
    img = cv2.resize(img, (64, 64))
    hog_vec = hog(
        img,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm='L2-Hys',
        visualize=False,
        feature_vector=True
    )
    return hog_vec

def compute_centroids_from_dataset(dataset_root, output_folder):
    # dictionnaire qui va stocker les vecteurs HOG par classe
    hog_per_class = {}

    # Parcours des 2 sous-dossiers
    for sub in os.listdir(dataset_root):
        sub_path = os.path.join(dataset_root, sub)
        if not os.path.isdir(sub_path):
            continue

        # Parcours des classes dans le sous-dossier
        for class_name in os.listdir(sub_path):
            class_path = os.path.join(sub_path, class_name)
            if not os.path.isdir(class_path):
                continue

            imgs = load_images_from_folder(class_path)
            if len(imgs) == 0:
                continue

            # Calcul des HOG pour chaque image
            hog_vectors = [compute_hog_features(img) for img in imgs]
            hog_vectors = np.array(hog_vectors)

            # Ajout au dictionnaire (concat si déjà existant)
            if class_name not in hog_per_class:
                hog_per_class[class_name] = hog_vectors
            else:
                hog_per_class[class_name] = np.vstack((hog_per_class[class_name], hog_vectors))

            print(f"[OK] {class_name} -> {len(imgs)} images traitées")

    # Calcul des centroides
    centroids = {}
    for cls, vectors in hog_per_class.items():
        centroids[cls] = np.mean(vectors, axis=0)

    # Sauvegarde dans un fichier .npz
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    save_path = os.path.join(output_folder, "centroids_hog.npz")
    np.savez(save_path, **centroids)

    print(f"\n[FIN] Centroides sauvegardés dans : {save_path}")
    return centroids

# -----------------------------

dataset_root = r"C:\Users\loicd\Desktop\Computer-Vision-\Projet_OCR_Document\Version_robuste\lettre_etalon"
output_folder = r"C:\Users\loicd\Desktop\Computer-Vision-\Projet_OCR_Document\Version_robuste\centroids"

centroids = compute_centroids_from_dataset(dataset_root, output_folder)

def plot_centroids_pca_clean(centroids):
    labels = list(centroids.keys())
    data = np.array([centroids[k] for k in labels])

    pca = PCA(n_components=2)
    data_2d = pca.fit_transform(data)

    plt.figure(figsize=(9, 7))
    plt.scatter(data_2d[:, 0], data_2d[:, 1], s=60)

    for i, label in enumerate(labels):
        plt.annotate(
            label,
            (data_2d[i, 0], data_2d[i, 1]),
            textcoords="offset points",
            xytext=(5, 5),   # décalage FIXE en pixels
            ha='left',
            fontsize=11
        )

    plt.title("Projection PCA des centroides HOG", fontsize=14)
    plt.xlabel("Composante principale 1")
    plt.ylabel("Composante principale 2")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    
plot_centroids_pca_clean(centroids)


def show_hog_example_per_class(dataset_root):
    plt.figure(figsize=(12, 8))
    idx = 1

    for sub in os.listdir(dataset_root):
        sub_path = os.path.join(dataset_root, sub)
        if not os.path.isdir(sub_path):
            continue

        for class_name in os.listdir(sub_path):
            class_path = os.path.join(sub_path, class_name)
            if not os.path.isdir(class_path):
                continue

            imgs = load_images_from_folder(class_path)
            if len(imgs) == 0:
                continue

            img = cv2.resize(imgs[0], (64, 64))
            hog_vec, hog_img = hog(
                img,
                orientations=9,
                pixels_per_cell=(8, 8),
                cells_per_block=(2, 2),
                block_norm='L2-Hys',
                visualize=True
            )

            plt.subplot(4, 4, idx)
            plt.imshow(hog_img, cmap='gray')
            plt.title(f"HOG - {class_name}")
            plt.axis("off")
            idx += 1

            if idx > 16:
                break
        if idx > 16:
            break

    plt.suptitle("Visualisation des descripteurs HOG par classe", fontsize=14)
    plt.tight_layout()
    plt.show()

show_hog_example_per_class(dataset_root)