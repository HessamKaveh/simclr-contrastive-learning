"""Stress-test any image classifier under camera corruptions.

    from sensoraug import stress_test
    rep = stress_test(predict, images, labels)    # predict: (n, H, W, 3) uint8 -> (n,) class ids
    print(rep)                                    # table: clean, each corruption at severity 1-3, group means

Corrupted images are seeded per image (seed = index * 100 + severity), so two models are always compared on
exactly the same degraded images.
"""
import numpy as np

from . import corruptions as C


class Report(dict):
    """accuracy[condition] plus group means; prints as a table."""

    def __str__(self):
        rows = [f"{'condition':16s} {'sev 1':>7s} {'sev 2':>7s} {'sev 3':>7s}",
                f"{'clean':16s} {100 * self['clean']:7.1f}"]
        for n in C.ALL:
            if f"{n}:1" in self:
                star = " *" if n in C.HELDOUT else ""
                rows.append(f"{(n + star):16s} " + " ".join(f"{100 * self[f'{n}:{s}']:7.1f}" for s in (1, 2, 3)))
        for g in ("sensor", "heldout"):
            if f"{g}_mean" in self:
                rows.append(f"{g + ' mean':16s} {100 * self[f'{g}_mean']:7.1f}  (all severities)")
        rows.append("* = held-out corruption, not used by SensorAugment by default")
        return "\n".join(rows)


def stress_test(predict, images, labels, corruptions=None, severities=(1, 2, 3), batch_size=256):
    images, labels = np.asarray(images), np.asarray(labels)
    corruptions = C.ALL if corruptions is None else corruptions

    def acc(X):
        pred = np.concatenate([np.asarray(predict(X[i:i + batch_size])) for i in range(0, len(X), batch_size)])
        return float((pred == labels).mean())

    rep = Report(clean=acc(images))
    for n in corruptions:
        for s in severities:
            X = np.stack([C.apply(x, n, s, np.random.default_rng(i * 100 + s)) for i, x in enumerate(images)])
            rep[f"{n}:{s}"] = acc(X)
    for g, names in (("sensor", C.SENSOR), ("heldout", C.HELDOUT)):
        keys = [f"{n}:{s}" for n in names for s in severities if f"{n}:{s}" in rep]
        if keys:
            rep[f"{g}_mean"] = float(np.mean([rep[k] for k in keys]))
    return rep
