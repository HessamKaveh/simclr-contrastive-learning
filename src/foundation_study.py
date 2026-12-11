"""Part 2: do frozen foundation encoders still need sensor-aware training, and can a label-free adapter fix them?

    python src/foundation_study.py prep                                  # CIFAR-10 + Imagenette-160 -> npz
    python src/foundation_study.py embed --dataset cifar --encoder dinov2_vits14
    python src/foundation_study.py analyze                               # -> results/foundation/*

Datasets: CIFAR-10 (32 px, 50,000 / 10,000) and Imagenette-160 (10 ImageNet classes, 160 px centre crops,
9,469 / 3,925). Corruptions are applied at the native resolution, before the encoder's resize to 224 px.

Per encoder and dataset the embeddings cached are: clean training images, M = 2 sensor-corrupted copies of every
training image (one random camera corruption at random strength each), and the test set clean and under
7 corruptions x 3 severities (seeded per image, as in part 1).

Methods compared (all with a frozen encoder and a linear head trained on 1 / 10 / 100 % of the labels):
  frozen            head on clean embeddings
  sensor_head       head on clean + corrupted embeddings of the labelled images
  adapter_plugin    label-free adapter (trained on all unlabelled training images) placed in front of the
                    unchanged 'frozen' head
  adapter_head      adapter, and the head retrained on adapted clean embeddings
  adapter_sensor    adapter, and the head trained on adapted clean + corrupted embeddings
"""
import argparse
import glob
import json
import os
import pickle
import sys
import tarfile
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sensoraug import corruptions as C  # noqa: E402

DS = os.path.expanduser("~/datasets")
CACHE = os.path.join(ROOT, "cache", "foundation")
RES = os.path.join(ROOT, "results", "foundation")
CONDS = ["clean"] + [f"{c}:{s}" for c in C.ALL for s in (1, 2, 3)]
FRACS = [0.01, 0.1, 1.0]
M = 2


# ---------------------------------------------------------------- data
def prep():
    out = os.path.join(DS, "portfolio", "cifar")
    os.makedirs(out, exist_ok=True)
    if not os.path.exists(os.path.join(out, "cifar10_test.npz")):
        with tarfile.open(os.path.join(DS, "cifar-10-python.tar.gz")) as t:
            t.extractall(DS)
        d = os.path.join(DS, "cifar-10-batches-py")
        for split, files in [("train", [f"data_batch_{i}" for i in range(1, 6)]), ("test", ["test_batch"])]:
            X, y = [], []
            for f in files:
                b = pickle.load(open(os.path.join(d, f), "rb"), encoding="bytes")
                X.append(b[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)); y += b[b"labels"]
            np.savez(os.path.join(out, f"cifar10_{split}.npz"), X=np.concatenate(X), y=np.array(y))
        print("cifar ready")
    f = os.path.join(DS, "imagenette", "imagenette160.npz")
    if not os.path.exists(f):
        import cv2
        root = os.path.join(DS, "imagenette")
        if not os.path.isdir(os.path.join(root, "imagenette2-160")):
            with tarfile.open(os.path.join(root, "imagenette2-160.tgz")) as t:
                t.extractall(root)
        root = os.path.join(root, "imagenette2-160")
        wnids = sorted(w for w in os.listdir(os.path.join(root, "train")) if w.startswith("n"))
        arr = {}
        for split, key in [("train", "train"), ("val", "test")]:
            X, y = [], []
            for c, w in enumerate(wnids):
                for p in sorted(glob.glob(os.path.join(root, split, w, "*.JPEG"))):
                    im = cv2.imread(p)[:, :, ::-1]
                    h, w_ = im.shape[:2]; s = 160 / min(h, w_)
                    im = cv2.resize(im, (max(160, round(w_ * s)), max(160, round(h * s))), interpolation=cv2.INTER_AREA)
                    h, w_ = im.shape[:2]
                    X.append(im[(h - 160) // 2:(h - 160) // 2 + 160, (w_ - 160) // 2:(w_ - 160) // 2 + 160]); y.append(c)
            arr[f"X_{key}"], arr[f"y_{key}"] = np.stack(X), np.array(y)
        np.savez(f, **arr, wnids=np.array(wnids))
        print("imagenette ready", arr["X_train"].shape, arr["X_test"].shape)


def load(dataset):
    if dataset == "cifar":
        d = os.path.join(DS, "portfolio", "cifar")
        tr, te = np.load(os.path.join(d, "cifar10_train.npz")), np.load(os.path.join(d, "cifar10_test.npz"))
        return tr["X"], tr["y"].astype(np.int64), te["X"], te["y"].astype(np.int64)
    d = np.load(os.path.join(DS, "imagenette", "imagenette160.npz"))
    return d["X_train"], d["y_train"], d["X_test"], d["y_test"]


def _corrupt_chunk(args):
    X, start, cond = args
    out = np.empty_like(X)
    name, s = cond.split(":")
    for i in range(len(X)):
        out[i] = C.apply(X[i], name, int(s), np.random.default_rng((start + i) * 100 + int(s)))
    return out


def corrupt_all(X, cond, workers=8):
    n = len(X); step = (n + workers * 4 - 1) // (workers * 4)
    with Pool(workers) as p:
        parts = p.map(_corrupt_chunk, [(X[i:i + step], i, cond) for i in range(0, n, step)])
    return np.concatenate(parts)


def embed(dataset, encoder):
    from sensoraug.encoders import load_encoder
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, f"{dataset}_{encoder}.npz")
    if os.path.exists(f):
        print("exists", f); return
    Xtr, ytr, Xte, yte = load(dataset)
    enc = load_encoder(encoder, batch_size=256)
    out = {"y_train": ytr, "y_test": yte, "train": enc(Xtr).numpy().astype(np.float16)}
    print(dataset, encoder, "train", out["train"].shape, flush=True)
    corr = []
    for m in range(M):  # copy m of image i: one random camera corruption, seed 10e6 + i*M + m
        Xc = np.empty_like(Xtr)
        for i0 in range(0, len(Xtr), 5000):
            Xc[i0:i0 + 5000] = _sensor_copies(Xtr[i0:i0 + 5000], i0, m)
        corr.append(enc(Xc).numpy().astype(np.float16))
    out["train_corrupt"] = np.stack(corr, 1)
    print(dataset, encoder, "train corrupted", out["train_corrupt"].shape, flush=True)
    for c in CONDS:
        Xc = Xte if c == "clean" else corrupt_all(Xte, c)
        out[f"test/{c}"] = enc(Xc).numpy().astype(np.float16)
    np.savez(f, **out)
    print("saved", f, flush=True)


def _sensor_chunk(args):
    X, start, m = args
    return np.stack([C.random_sensor(X[i], np.random.default_rng(10_000_000 + (start + i) * M + m), p=1.0)
                     for i in range(len(X))])


def _sensor_copies(X, start, m, workers=8):
    step = (len(X) + workers * 4 - 1) // (workers * 4)
    with Pool(workers) as p:
        return np.concatenate(p.map(_sensor_chunk, [(X[i:i + step], start + i, m) for i in range(0, len(X), step)]))


# ---------------------------------------------------------------- analysis
def label_subset(y, frac, seed=0):
    if frac >= 1:
        return np.arange(len(y))
    rng = np.random.default_rng(seed)
    k = len(np.unique(y)); per = max(1, int(round(frac * len(y) / k)))
    return np.sort(np.concatenate([rng.choice(np.where(y == c)[0], per, replace=False) for c in range(k)]))


def linear_head(x, y, dev, epochs=None, seed=0):
    """Multinomial logistic regression on standardised features (as in part 1)."""
    import torch
    import torch.nn.functional as F
    torch.manual_seed(seed)
    x = torch.as_tensor(x, dtype=torch.float32)
    mu, sd = x.mean(0), x.std(0) + 1e-6
    xs, yt = ((x - mu) / sd).to(dev), torch.as_tensor(y).to(dev)
    W = torch.nn.Linear(x.shape[1], int(yt.max()) + 1).to(dev)
    opt = torch.optim.AdamW(W.parameters(), lr=1e-3, weight_decay=5e-2)
    bs = min(512, len(yt))
    epochs = epochs or max(30, min(200, int(200_000 / len(yt))))
    for _ in range(epochs):
        perm = torch.randperm(len(yt), device=dev)
        for i in range(0, len(yt), bs):
            j = perm[i:i + bs]
            loss = F.cross_entropy(W(xs[j]), yt[j])
            opt.zero_grad(); loss.backward(); opt.step()
    W.eval()
    return lambda f: W(((torch.as_tensor(f, dtype=torch.float32) - mu) / sd).to(dev)).argmax(1).cpu().numpy()


def summarise(acc):
    r = dict(acc)
    for grp, names in [("sensor", C.SENSOR), ("heldout", C.HELDOUT)]:
        r[f"{grp}_mean"] = float(np.mean([acc[f"{n}:{s}"] for n in names for s in (1, 2, 3)]))
        r[f"{grp}_mean_s3"] = float(np.mean([acc[f"{n}:3"] for n in names]))
    return r


def analyze_one(f, dev):
    from sensoraug.adapter import SensorAdapter
    d = np.load(f)
    ytr, yte = d["y_train"], d["y_test"]
    classes = np.unique(ytr)  # caches built before the wnid fix label Imagenette 1..10
    ytr, yte = np.searchsorted(classes, ytr), np.searchsorted(classes, yte)
    ztr, zc = d["train"].astype(np.float32), d["train_corrupt"].astype(np.float32)
    test = {c: d[f"test/{c}"].astype(np.float32) for c in CONDS}
    ad = SensorAdapter(ztr.shape[1], device=dev).fit(ztr, zc)
    gtr, gc = ad(ztr).numpy(), ad(zc.reshape(-1, zc.shape[-1])).numpy().reshape(zc.shape)
    gtest = {c: ad(z).numpy() for c, z in test.items()}
    R = {}
    for frac in FRACS:
        for seed in ([0, 1, 2] if frac < 1 else [0]):
            idx = label_subset(ytr, frac, seed)
            n = len(idx)
            aug = lambda a, b: (np.concatenate([a[idx]] + [b[idx, m] for m in range(M)]), np.tile(ytr[idx], M + 1))  # noqa: E731
            heads = {
                "frozen": (linear_head(ztr[idx], ytr[idx], dev, seed=seed), test),
                "sensor_head": (linear_head(*aug(ztr, zc), dev, epochs=max(30, min(200, int(200_000 / n))), seed=seed), test),
            }
            heads["adapter_plugin"] = (heads["frozen"][0], gtest)
            heads["adapter_head"] = (linear_head(gtr[idx], ytr[idx], dev, seed=seed), gtest)
            heads["adapter_sensor"] = (linear_head(*aug(gtr, gc), dev, epochs=max(30, min(200, int(200_000 / n))), seed=seed), gtest)
            for name, (h, zt) in heads.items():
                acc = {c: float((h(zt[c]) == yte).mean()) for c in CONDS}
                R.setdefault(f"{name}_f{frac:g}", []).append(acc)
    # nearest-prototype classifier with 5 images per class (the teachable setting), 3 draws
    for seed in range(3):
        rng = np.random.default_rng(100 + seed)
        sup = np.concatenate([rng.choice(np.where(ytr == c)[0], 5, replace=False) for c in np.unique(ytr)])
        for name, (zs, zt) in {"proto5_frozen": (ztr, test), "proto5_adapter": (gtr, gtest)}.items():
            P = np.stack([zs[sup][ytr[sup] == c].mean(0) for c in np.unique(ytr)])
            R.setdefault(name, []).append({c: float(((zt[c] @ P.T).argmax(1) == yte).mean()) for c in CONDS})
    # how many unlabelled images does the adapter need? (head: frozen, 1 % labels, seed 0)
    head = linear_head(ztr[label_subset(ytr, 0.01, 0)], ytr[label_subset(ytr, 0.01, 0)], dev, seed=0)
    for n_unl in [100, 300, 1000, 3000]:
        if n_unl >= len(ztr):
            continue
        sub = np.random.default_rng(n_unl).choice(len(ztr), n_unl, replace=False)
        a = SensorAdapter(ztr.shape[1], device=dev).fit(ztr[sub], zc[sub], epochs=max(30, int(30 * 3000 / n_unl)))
        R[f"adapter_plugin_unl{n_unl}_f0.01"] = [{c: float((head(a(z).numpy()) == yte).mean()) for c, z in test.items()}]
    out = {}
    for k, runs in R.items():
        mean = {c: float(np.mean([r[c] for r in runs])) for c in CONDS}
        out[k] = summarise(mean) | {"n_runs": len(runs)}
    out["_n_train"] = int(len(ztr))
    return out, ad


def cross(f_head, ad_other, dev):
    """Adapter trained on the other dataset's unlabelled images, in front of this dataset's 1 % frozen head."""
    d = np.load(f_head)
    classes = np.unique(d["y_train"])
    ytr, yte = np.searchsorted(classes, d["y_train"]), np.searchsorted(classes, d["y_test"])
    ztr = d["train"].astype(np.float32)
    runs = []
    for seed in range(3):
        idx = label_subset(ytr, 0.01, seed)
        h = linear_head(ztr[idx], ytr[idx], dev, seed=seed)
        runs.append({c: float((h(ad_other(d[f"test/{c}"].astype(np.float32)).numpy()) == yte).mean()) for c in CONDS})
    return summarise({c: float(np.mean([r[c] for r in runs])) for c in CONDS})


def analyze():
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(RES, exist_ok=True)
    R, ADS = {}, {}
    for f in sorted(glob.glob(os.path.join(CACHE, "*.npz"))):
        tag = os.path.basename(f)[:-4]
        R[tag], ADS[tag] = analyze_one(f, dev)
        os.makedirs(os.path.join(CACHE, "adapters"), exist_ok=True)
        ADS[tag].save(os.path.join(CACHE, "adapters", f"{tag}.pt"))
        for k, v in R[tag].items():
            if not k.startswith("_"):
                print(f"{tag:28s} {k:30s} clean {v['clean']:.3f} sensor {v['sensor_mean']:.3f} heldout {v['heldout_mean']:.3f}", flush=True)
    for enc in {t.split("_", 1)[1] for t in R}:
        a, b = f"cifar_{enc}", f"imagenette_{enc}"
        if a in R and b in R:
            for tgt, src in [(a, b), (b, a)]:
                v = cross(os.path.join(CACHE, tgt + ".npz"), ADS[src], dev)
                R[tgt][f"adapter_from_{src.split('_')[0]}_f0.01"] = v
                print(f"{tgt:28s} adapter trained on {src.split('_')[0]:10s} clean {v['clean']:.3f} sensor {v['sensor_mean']:.3f} heldout {v['heldout_mean']:.3f}", flush=True)
    json.dump(R, open(os.path.join(RES, "foundation.json"), "w"), indent=1)
    figures(R)


METH = {"frozen": ("frozen encoder + head", "#999999", "o"),
        "sensor_head": ("head trained with sensor aug (labels)", "#1f4e9c", "s"),
        "adapter_plugin": ("label-free adapter + unchanged head", "#c0392b", "D")}
NAMES = {"dinov2_vits14": "DINOv2-S/14", "clip_vitb16": "CLIP ViT-B/16", "cifar": "CIFAR-10 (32 px)",
         "imagenette": "Imagenette (160 px)"}


def figures(R=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    R = R or json.load(open(os.path.join(RES, "foundation.json")))
    tags = [t for t in ["imagenette_dinov2_vits14", "imagenette_clip_vitb16", "cifar_dinov2_vits14", "cifar_clip_vitb16"] if t in R]
    # 1. label efficiency: rows = dataset/encoder, columns = clean / camera / held out
    fig, axs = plt.subplots(len(tags), 3, figsize=(13, 2.9 * len(tags)), squeeze=False)
    for r, t in enumerate(tags):
        ds, enc = t.split("_", 1)
        for c, (key, title) in enumerate([("clean", "clean"), ("sensor_mean", "camera corruptions"),
                                          ("heldout_mean", "held-out corruptions")]):
            ax = axs[r, c]
            for m, (lab, col, mk) in METH.items():
                ax.plot([1, 10, 100], [100 * R[t][f"{m}_f{f:g}"][key] for f in FRACS], mk + "-", color=col, label=lab)
            ax.set_xscale("log"); ax.set_xticks([1, 10, 100]); ax.set_xticklabels(["1 %", "10 %", "100 %"])
            ax.grid(alpha=.3); ax.set_title(f"{NAMES[enc]}, {NAMES[ds]}: {title}", fontsize=9)
            if c == 0:
                ax.set_ylabel("accuracy (%)")
            if r == len(tags) - 1:
                ax.set_xlabel("labelled training images")
    axs[0, 0].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(RES, "adapter.png"), dpi=120); plt.close()
    # 2. per corruption, severity 3, 1 % labels, one panel per tag
    fig, axs = plt.subplots(1, len(tags), figsize=(4.2 * len(tags), 3.6), sharey=True, squeeze=False)
    for ax, t in zip(axs[0], tags):
        ds, enc = t.split("_", 1)
        w = 0.27
        for i, (m, (lab, col, _)) in enumerate(METH.items()):
            ax.bar(np.arange(len(C.ALL)) + (i - 1) * w, [100 * R[t][f"{m}_f0.01"][f"{n}:3"] for n in C.ALL], w, color=col, label=lab)
        ax.set_xticks(range(len(C.ALL)))
        ax.set_xticklabels([n.replace("_", " ") + (" *" if n in C.HELDOUT else "") for n in C.ALL], rotation=40, ha="right", fontsize=8)
        ax.axvline(3.5, color="k", lw=0.8, ls=":"); ax.grid(axis="y", alpha=.3)
        ax.set_title(f"{NAMES[enc]}, {NAMES[ds]}", fontsize=9)
    axs[0, 0].set_ylabel("accuracy at severity 3,\n1 % labels (%)")
    h, lab = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, fontsize=9, frameon=False)
    plt.tight_layout(rect=(0, 0, 1, 0.9)); plt.savefig(os.path.join(RES, "per_corruption.png"), dpi=120); plt.close()
    # 3. unlabelled images needed
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for t in tags:
        ds, enc = t.split("_", 1)
        ns = [n for n in [100, 300, 1000, 3000] if f"adapter_plugin_unl{n}_f0.01" in R[t]] + [R[t]["_n_train"]]
        v = [R[t][f"adapter_plugin_unl{n}_f0.01"]["sensor_mean"] for n in ns[:-1]] + [R[t]["adapter_plugin_f0.01"]["sensor_mean"]]
        ln, = ax.plot(ns, 100 * np.array(v), "o-", label=f"{NAMES[enc]}, {ds}")
        ax.axhline(100 * R[t]["frozen_f0.01"]["sensor_mean"], color=ln.get_color(), ls=":", lw=1)
    ax.set_xscale("log"); ax.set_xlabel("unlabelled images used to train the adapter"); ax.grid(alpha=.3)
    ax.set_ylabel("camera corruptions, 1 % labels (%)"); ax.set_title("dotted: without adapter", fontsize=9)
    ax.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(RES, "unlabelled.png"), dpi=120); plt.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "embed", "analyze", "figures"])
    ap.add_argument("--dataset", default="cifar", choices=["cifar", "imagenette"])
    ap.add_argument("--encoder", default="dinov2_vits14")
    a = ap.parse_args()
    if a.cmd == "prep":
        prep()
    elif a.cmd == "embed":
        embed(a.dataset, a.encoder)
    elif a.cmd == "figures":
        figures()
    else:
        analyze()
