
import os
import numpy as np
import cv2
from skimage.feature import hog

DATA, IMG = "/content/fruits", 64

def load_data():

    classes = sorted(os.listdir(DATA))

    X, y = [], []

    for i, c in enumerate(classes):

        for f in sorted(os.listdir(f"{DATA}/{c}")):

            im = cv2.imread(f"{DATA}/{c}/{f}")

            if im is None:
                continue

            im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

            X.append(cv2.resize(im, (IMG, IMG)))
            y.append(i)

    return (
        np.array(X, dtype=np.uint8),
        np.array(y),
        classes
    )


def hand_features(img):

    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)

    hist = cv2.calcHist(
        [hsv], [0, 1, 2], None,
        [8, 4, 4],
        [0, 180, 0, 256, 0, 256]
    )

    hist = cv2.normalize(hist, hist).flatten()

    px = img.reshape(-1, 3)

    stats = np.concatenate([
        px.mean(0),
        px.std(0)
    ]) / 255.

    gray = cv2.cvtColor(
        img,
        cv2.COLOR_RGB2GRAY
    )

    h = hog(
        gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2)
    )

    return np.concatenate([hist, stats, h])
