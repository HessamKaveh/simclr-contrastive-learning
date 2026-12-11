"""Training-time camera augmentation as a drop-in torchvision transform.

    from torchvision import transforms as T
    from sensoraug import SensorAugment
    tf = T.Compose([T.RandomResizedCrop(224), SensorAugment(p=0.5), T.ToTensor()])

Accepts a PIL image or an (H, W, 3) uint8 array and returns the same type.
"""
import numpy as np

from . import corruptions as C


class SensorAugment:
    def __init__(self, p=0.5, kinds=None, seed=None):
        kinds = list(C.SENSOR if kinds is None else kinds)
        unknown = set(kinds) - set(C.ALL)
        if unknown:
            raise ValueError(f"unknown corruptions {sorted(unknown)}; choose from {C.ALL}")
        self.p, self.kinds = p, kinds
        self.rng = np.random.default_rng(seed)

    def __call__(self, img):
        is_pil = hasattr(img, "convert")
        x = np.asarray(img.convert("RGB")) if is_pil else np.asarray(img)
        if x.ndim != 3 or x.shape[2] != 3 or x.dtype != np.uint8:
            raise TypeError("SensorAugment expects an RGB PIL image or an (H, W, 3) uint8 array")
        y = C.random_sensor(x, self.rng, p=self.p, kinds=self.kinds)
        if is_pil:
            from PIL import Image
            return Image.fromarray(y)
        return y

    def __repr__(self):
        return f"SensorAugment(p={self.p}, kinds={self.kinds})"
