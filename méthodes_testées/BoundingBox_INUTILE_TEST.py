import cv2
import numpy as np
import os
import matplotlib.pyplot as plt 
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import DBSCAN
from sklearn.mixture import GaussianMixture

path = r"C:\Users\loicd\Desktop\Computer-Vision-\Projet_OCR_Document\Version_robuste\Traitement_Step\homographie"

# Charger une image
image_name = os.listdir(path)[0]
image_path = os.path.join(path, image_name)
img = cv2.imread(image_path,cv2.IMREAD_GRAYSCALE)
x,y = img.shape

class Box:
    def __init__(self, xmin, ymin, xmax, ymax, depth=0):
        self.xmin = xmin
        self.ymin = ymin
        self.xmax = xmax
        self.ymax = ymax
        self.depth = depth

        self.center = ((xmin + xmax) // 2, (ymin + ymax) // 2)
        
        self.upper_right = None
        self.upper_left = None
        self.lower_right = None
        self.lower_left = None
        
    def split(self):
        xmid = (self.xmin + self.xmax) // 2
        ymid = (self.ymin + self.ymax) // 2

        if xmid == self.xmin or xmid == self.xmax or \
        ymid == self.ymin or ymid == self.ymax:
            return False

        d = self.depth + 1

        self.upper_right = Box(xmid, ymid, self.xmax, self.ymax, d)
        self.upper_left  = Box(self.xmin, ymid, xmid, self.ymax, d)
        self.lower_right = Box(xmid, self.ymin, self.xmax, ymid, d)
        self.lower_left  = Box(self.xmin, self.ymin, xmid, ymid, d)

        return True

        
    def GetBox(self):
        return self.xmin, self.ymin, self.xmax, self.ymax

    def is_inside(self, point):
        x, y = point
        return (self.xmin <= x <= self.xmax and
                self.ymin <= y <= self.ymax)
    
    def max_depth(self):
        if self.upper_right is None:
            return self.depth

        return max(
            self.upper_right.max_depth(),
            self.upper_left.max_depth(),
            self.lower_right.max_depth(),
            self.lower_left.max_depth()
        )
    def get_leaf(self):
        """
        Renvoie la liste des feuilles (leaf boxes) de l'arbre.
        """
        if self.upper_right is None:
            return [self]

        leaves = []
        leaves += self.upper_right.get_leaf()
        leaves += self.upper_left.get_leaf()
        leaves += self.lower_right.get_leaf()
        leaves += self.lower_left.get_leaf()
        return leaves


def contains_dark_pixel(img, box, threshold=3, min_noir=10):
    region = img[box.xmin:box.xmax, box.ymin:box.ymax]
    
    # Nombre de pixels noirs
    nb_noirs = np.sum(region < threshold)
    
    # split seulement si densité suffisante
    return nb_noirs >= min_noir


def build_quadtree(img, box, max_depth=7, threshold=3, min_noir=10):
    if box.depth >= max_depth:
        return

    if not contains_dark_pixel(img, box, threshold, min_noir):
        return

    if not box.split():
        return

    build_quadtree(img, box.upper_right, max_depth, threshold, min_noir)
    build_quadtree(img, box.upper_left,  max_depth, threshold, min_noir)
    build_quadtree(img, box.lower_right, max_depth, threshold, min_noir)
    build_quadtree(img, box.lower_left,  max_depth, threshold, min_noir)


def quadtree(img, max_depth=7, threshold=3, min_noir=10):
    h, w = img.shape
    root = Box(0, 0, h, w)
    build_quadtree(img, root, max_depth, threshold, min_noir)
    return root


def draw_box(ax, box, color='red'):
    xmin, ymin, xmax, ymax = box.GetBox()
    width = xmax - xmin
    height = ymax - ymin
    rect = plt.Rectangle((ymin, xmin), height, width, fill=False, edgecolor=color, linewidth=0.5)
    ax.add_patch(rect)


def draw_quadtree(img, root):
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(img, cmap='gray')

    def recurse(box):
        if box is None:
            return
        draw_box(ax, box)

        if box.upper_right is not None:
            recurse(box.upper_right)
            recurse(box.upper_left)
            recurse(box.lower_right)
            recurse(box.lower_left)

    recurse(root)
    plt.axis('off')
    plt.show()


# ---- QUADTREE ----
qt = quadtree(img, max_depth=8, threshold=2, min_noir=4)
leaves = qt.get_leaf()
centers = np.array([b.center for b in leaves])

#--- affichage des leaf boxes ---
fig, ax = plt.subplots(figsize=(10, 10))
ax.imshow(img, cmap='gray')
ax.axis('off')

for b in leaves:
    xmin, ymin, xmax, ymax = b.GetBox()
    width = ymax - ymin
    height = xmax - xmin

    rect = plt.Rectangle((ymin, xmin), width, height, fill=False, edgecolor='red', linewidth=0.5)
    ax.add_patch(rect)

plt.show()



