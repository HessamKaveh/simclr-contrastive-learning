"""Camera corruptions for RGB images of any size (uint8 HWC in, uint8 HWC out).

SENSOR  = what a robot camera produces: motion blur, sensor noise, low light, JPEG compression. These are the
          ones used as training-time augmentation.
HELDOUT = corruptions that are never used for training, to test whether robustness transfers.

Strengths are defined at 32 px (CIFAR-10) and scaled with the image width, so a severity means the same
visual damage at 32 px and at 640 px: a motion-blur streak covers the same share of the image. At 32 px the
output is identical to version 1 of this repository.
"""
import cv2
import numpy as np

SENSOR = ["motion_blur", "gaussian_noise", "low_light", "jpeg"]
HELDOUT = ["defocus_blur", "contrast", "pixelate"]
ALL = SENSOR + HELDOUT
LEVELS = {  # severity 1, 2, 3 (spatial ones in pixels at 32 px width)
    "motion_blur": [3, 5, 7], "gaussian_noise": [0.04, 0.08, 0.14], "low_light": [1, 2, 3], "jpeg": [20, 10, 5],
    "defocus_blur": [1.0, 1.5, 2.0], "contrast": [0.4, 0.25, 0.15], "pixelate": [16, 12, 8],
}
LOW_LIGHT = {1: (0.5, 1.5, 0.02), 2: (0.3, 2.0, 0.035), 3: (0.18, 2.5, 0.05)}  # gain, gamma, read noise


def _scale(x):
    return x.shape[1] / 32.0


def motion_blur(x, k, rng):
    """Linear motion streak of k pixels (at 32 px width) in a random direction."""
    k = int(round(k * _scale(x)))
    if k < 2:
        return x
    k += 1 - k % 2  # odd, so the kernel is centred
    kern = np.zeros((k, k), np.float32); kern[k // 2] = 1.0 / k
    M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1.0)
    kern = cv2.warpAffine(kern, M, (k, k)); kern /= kern.sum()
    return cv2.filter2D(x, -1, kern)


def gaussian_noise(x, sd, rng):
    """Additive sensor noise, sd as a fraction of the full range."""
    return np.clip(x.astype(np.float32) + rng.normal(0, sd * 255, x.shape), 0, 255).astype(np.uint8)


def low_light(x, s, rng):
    """Under-exposure: gain, gamma and read noise. s = 1, 2, 3 or a continuous strength in [0, 3]."""
    if isinstance(s, (int, np.integer)) and s in LOW_LIGHT:
        gain, gamma, sd = LOW_LIGHT[s]
    else:
        t = s / 3
        gain, gamma, sd = 1 - 0.82 * t, 1 + 1.5 * t, 0.05 * t
    y = gain * (x.astype(np.float32) / 255.0) ** gamma + rng.normal(0, sd, x.shape)
    return np.clip(y * 255, 0, 255).astype(np.uint8)


def jpeg(x, q, rng):
    ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(x[:, :, ::-1]), [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1].copy()


def defocus_blur(x, r, rng):
    """Disk blur of radius r pixels (at 32 px width)."""
    r = r * _scale(x)
    k = int(2 * np.ceil(r) + 1)
    yy, xx = np.mgrid[-(k // 2):k // 2 + 1, -(k // 2):k // 2 + 1]
    disk = ((xx ** 2 + yy ** 2) <= r ** 2).astype(np.float32); disk /= disk.sum()
    return cv2.filter2D(x, -1, disk)


def contrast(x, c, rng):
    m = x.reshape(-1, 3).mean(0)
    return np.clip((x.astype(np.float32) - m) * c + m, 0, 255).astype(np.uint8)


def pixelate(x, s, rng):
    """Downsample to s/32 of the size, then nearest-neighbour upsample."""
    h, w = x.shape[:2]
    f = s / 32.0
    small = cv2.resize(x, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def apply(x, name, severity, rng=None):
    """Apply corruption `name` at severity 1, 2 or 3."""
    if name not in LEVELS:
        raise ValueError(f"unknown corruption {name!r}; choose from {ALL}")
    if severity not in (1, 2, 3):
        raise ValueError("severity must be 1, 2 or 3")
    rng = np.random.default_rng() if rng is None else rng
    x = np.ascontiguousarray(x)
    return globals()[name](x, LEVELS[name][severity - 1] if name != "low_light" else severity, rng)


def random_sensor(x, rng=None, p=0.5, kinds=None):
    """Training-time augmentation: with probability p, one camera corruption at a random strength."""
    rng = np.random.default_rng() if rng is None else rng
    if rng.random() > p:
        return x
    kinds = SENSOR if kinds is None else kinds
    name = kinds[rng.integers(len(kinds))]
    x = np.ascontiguousarray(x)
    if name == "motion_blur":
        return motion_blur(x, rng.choice([3, 5, 7]), rng)
    if name == "gaussian_noise":
        return gaussian_noise(x, rng.uniform(0, 0.14), rng)
    if name == "low_light":
        return low_light(x, rng.uniform(0, 3), rng)
    if name == "jpeg":
        return jpeg(x, rng.integers(5, 60), rng)
    return apply(x, name, int(rng.integers(1, 4)), rng)
