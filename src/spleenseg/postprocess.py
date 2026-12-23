import numpy as np
from scipy import ndimage


def largest_component(mask):
    labeled, count = ndimage.label(mask)
    if count <= 1:
        return mask.astype(np.uint8)
    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    return (labeled == sizes.argmax()).astype(np.uint8)


def to_mask(probability, keep_largest=True, threshold=0.5):
    mask = (probability >= threshold).astype(np.uint8)
    return largest_component(mask) if keep_largest and mask.any() else mask
