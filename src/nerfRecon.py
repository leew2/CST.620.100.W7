import os
import imageio
import numpy as np
import matplotlib.pyplot as plt

def getdata():
    # get image
    path = './data/neft_images'
    files = sorted(os.listdir(path))
    images = [imageio.imread(os.path.join(path, fname)) for fname in files]
    # process img
    images_P = [img / 255 for img in images]

    fig, axes = plt.subplots(1, len(images_P[:4]), figsize=(12,4))
    for i, img in enumerate(images_P[:4]):
        axes[i].imshow(img)
        axes[i].axes('off')
    plt.show()

    return images_P
