"""Frozen image encoders: uint8 RGB images -> L2-normalised embeddings.

    enc = load_encoder("dinov2_vits14")       # torch.hub download on first use
    z = enc(images)                           # (n, H, W, 3) uint8 array or list of equal-size arrays -> (n, d) tensor

dinov2_vits14 / dinov2_vitb14  DINOv2 (Oquab et al., 2023), CLS token, resized to 224 x 224
clip_vitb16                    CLIP ViT-B/16 image tower (Radford et al., 2021), via transformers
simclr_sensor / simclr_std     the CIFAR-10 ResNet-18 encoders of this repository (32 x 32 input),
                               downloaded from the v2.0.0 release
"""
import os

import numpy as np

ENCODERS = ["dinov2_vits14", "dinov2_vitb14", "clip_vitb16", "simclr_sensor", "simclr_std"]
RELEASE = "https://github.com/HessamKaveh/simclr-contrastive-learning/releases/download/v2.0.0/{}.pt"
CIFAR_MEAN, CIFAR_STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)


def _cifar_resnet18():
    import torch.nn as nn
    import torchvision.models as models
    r = models.resnet18(weights=None)
    r.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    r.maxpool, r.fc = nn.Identity(), nn.Identity()
    return r


class Encoder:
    def __init__(self, name, device=None, batch_size=256, weights=None):
        import torch
        self.name, self.batch = name, batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.size = 224
        if name.startswith("dinov2"):
            self.net = torch.hub.load("facebookresearch/dinov2", name, verbose=False)
            self.mean, self.std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
            self._fwd = lambda x: self.net(x)
        elif name == "clip_vitb16":
            from transformers import CLIPVisionModelWithProjection
            self.net = CLIPVisionModelWithProjection.from_pretrained("openai/clip-vit-base-patch16")
            self.mean, self.std = (0.4815, 0.4578, 0.4082), (0.2686, 0.2613, 0.2758)
            self._fwd = lambda x: self.net(pixel_values=x).image_embeds
        elif name in ("simclr_sensor", "simclr_std"):
            self.net = _cifar_resnet18()
            if weights is None:
                weights = os.path.join(torch.hub.get_dir(), "sensoraug", f"{name}.pt")
                if not os.path.exists(weights):
                    os.makedirs(os.path.dirname(weights), exist_ok=True)
                    torch.hub.download_url_to_file(RELEASE.format(name), weights)
            sd = torch.load(weights, map_location="cpu")
            self.net.load_state_dict({k.removeprefix("net."): v for k, v in sd.items()})
            self.mean, self.std, self.size = CIFAR_MEAN, CIFAR_STD, 32
            self._fwd = lambda x: self.net(x)
        else:
            raise ValueError(f"unknown encoder {name!r}; choose from {ENCODERS}")
        self.net = self.net.to(self.device).eval()
        self.dim = int(self(np.zeros((1, 32, 32, 3), np.uint8)).shape[1])

    def preprocess(self, batch):
        import torch
        import torch.nn.functional as F
        x = torch.from_numpy(np.ascontiguousarray(batch)).to(self.device).permute(0, 3, 1, 2).float() / 255
        if x.shape[-1] != self.size or x.shape[-2] != self.size:
            x = F.interpolate(x, size=(self.size, self.size), mode="bicubic", align_corners=False,
                              antialias=x.shape[-1] > self.size).clamp(0, 1)
        m = torch.tensor(self.mean, device=self.device).view(1, 3, 1, 1)
        s = torch.tensor(self.std, device=self.device).view(1, 3, 1, 1)
        return (x - m) / s

    def __call__(self, images):
        import torch
        if isinstance(images, (list, tuple)):
            images = np.stack([np.asarray(im.convert("RGB") if hasattr(im, "convert") else im) for im in images])
        zs = []
        with torch.no_grad():
            for i in range(0, len(images), self.batch):
                x = self.preprocess(images[i:i + self.batch])
                with torch.autocast("cuda", enabled=self.device != "cpu"):
                    z = self._fwd(x).float()
                zs.append(torch.nn.functional.normalize(z, dim=1).cpu())
        return torch.cat(zs)


def load_encoder(name="dinov2_vits14", device=None, **kw):
    return Encoder(name, device, **kw)
