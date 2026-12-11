import cv2
import numpy as np
from skimage.feature import hog

def extract_single_features(img: np.ndarray, orientations: int = 9, pixels_per_cell: tuple[int, int] = (7, 7), cells_per_block: tuple[int, int] = (2, 2)) -> np.ndarray:
    hog_vec = hog(img, orientations=orientations, pixels_per_cell=pixels_per_cell, cells_per_block=cells_per_block, block_norm="L2-Hys", feature_vector=True).astype(np.float32)
    moments = cv2.moments(img)
    hu = cv2.HuMoments(moments).flatten()
    hu_log = -np.sign(hu) * np.log10(np.abs(hu) + 1e-12)
    return np.concatenate([hog_vec, hu_log.astype(np.float32)], axis=0)

def extract_features(X_prep: np.ndarray, orientations: int = 9, pixels_per_cell: tuple[int, int] = (7, 7), cells_per_block: tuple[int, int] = (2, 2)) -> np.ndarray:
    return np.vstack([extract_single_features(img, orientations, pixels_per_cell, cells_per_block) for img in X_prep]).astype(np.float32)
