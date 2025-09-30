import cv2
import numpy as np

# Carregar imatges en float32
def load_img(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError(f"No s'ha pogut carregar {path}")
    return img.astype(np.float32) / 255.0   # passem a [0,1]

# Normalitzar per visualitzar
def normalize(img):
    img_min, img_max = img.min(), img.max()
    return (img - img_min) / (img_max - img_min + 1e-8)

# Paths
rgb_path = r"interiorverse\data\008_im.png"        # imatge observada
albedo_path = r"interiorverse\data\008_albedo.png" # albedo

# Carrega
I = load_img(rgb_path)      # RGB
A = load_img(albedo_path)   # Albedo

# Evitar divisions per zero
eps = 1e-6
S = I / (A + eps)

# Normalitza shading per visualització
S_vis = normalize(S)

# Guarda resultats
cv2.imwrite("shading2.png", (S_vis*255).astype(np.uint8))   # shading normalitzat
