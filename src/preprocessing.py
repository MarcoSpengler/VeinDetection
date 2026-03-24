import cv2
import numpy as np
import os


image_path = "../save_dir/cam2/arm_nir.png"
image = cv2.imread(image_path)
cv2.imshow("image", image)
image_resized = cv2.resize(image, (500, 600))
image_bw = cv2.cvtColor(image_resized, cv2.COLOR_BGR2GRAY)
clahe = cv2.createCLAHE(clipLimit=50, tileGridSize=(100, 100))
clahe_img = np.clip(clahe.apply(image_bw), 0, 255).astype(np.uint8)
cv2.imwrite("../save_dir/clahe/clahe.png", clahe_img)
