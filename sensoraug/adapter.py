"""Label-free sensor adapter for a frozen encoder.

A small residual MLP g that sits between a frozen encoder f and whatever already uses its embeddings
(a linear head, a nearest-neighbour memory, a detector head). It is trained on unlabelled images only:

    g(f(corrupt(x))) ~ f(x)      pull embeddings of degraded images back to the clean ones
    g(f(x))          ~ f(x)      leave clean images where they were

Because g maps into the encoder's own embedding space, heads trained on clean embeddings keep working
without retraining.

    ad = SensorAdapter(dim=384).fit(z_clean, z_corrupt)   # (n, d) and (n, m, d) L2-normalised embeddings
    z = ad(z_test)
"""
import numpy as np


class SensorAdapter:
    def __init__(self, dim, hidden=1024, device=None):
        import torch
        import torch.nn as nn
        self.dim, self.hidden = dim, hidden
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)).to(self.device)
        nn.init.zeros_(self.net[2].weight); nn.init.zeros_(self.net[2].bias)  # starts as the identity

    def _g(self, z):
        import torch.nn.functional as F
        return F.normalize(z + self.net(z), dim=-1)

    def fit(self, z_clean, z_corrupt, epochs=30, lr=1e-3, batch_size=512, clean_weight=1.0, seed=0):
        """z_clean (n, d); z_corrupt (n, m, d): m degraded copies of each image, all L2-normalised."""
        import torch
        torch.manual_seed(seed)
        zc = torch.as_tensor(np.asarray(z_clean), dtype=torch.float32, device=self.device)
        zk = torch.as_tensor(np.asarray(z_corrupt), dtype=torch.float32, device=self.device)
        if zk.dim() == 2:
            zk = zk[:, None]
        n, m = zk.shape[:2]
        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-4)
        steps = epochs * ((n + batch_size - 1) // batch_size)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
        self.net.train()
        for _ in range(epochs):
            perm = torch.randperm(n, device=self.device)
            for i in range(0, n, batch_size):
                j = perm[i:i + batch_size]
                k = torch.randint(0, m, (len(j),), device=self.device)
                t = zc[j]
                loss = (1 - (self._g(zk[j, k]) * t).sum(-1)).mean() + clean_weight * (1 - (self._g(t) * t).sum(-1)).mean()
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        self.net.eval()
        return self

    def __call__(self, z):
        import torch
        out = []
        with torch.no_grad():
            z = torch.as_tensor(np.asarray(z), dtype=torch.float32)
            for i in range(0, len(z), 8192):
                out.append(self._g(z[i:i + 8192].to(self.device)).cpu())
        return torch.cat(out)

    def save(self, path):
        import torch
        torch.save({"dim": self.dim, "hidden": self.hidden, "state": self.net.state_dict()}, path)

    @classmethod
    def load(cls, path, device=None):
        import torch
        d = torch.load(path, map_location="cpu")
        ad = cls(d["dim"], d["hidden"], device)
        ad.net.load_state_dict(d["state"]); ad.net.eval()
        return ad
