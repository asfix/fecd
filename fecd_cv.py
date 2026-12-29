"""
Classification of Fuchs endothelial corneal dystrophy (FECD) in in vivo confocal microscopy images.

Trains 11 EfficientNet models with stratified 5-fold cross-validation and computes all results of the paper.

    python fecd_cv.py                      train all models, then write tables and figures
    python fecd_cv.py --models B0 B6       train selected models only
    python fecd_cv.py --report             recompute tables and figures from saved predictions (no GPU needed)
    python fecd_cv.py --smoke              quick test of the whole pipeline (tiny images, 1 epoch)

See README.md for the data format.
"""
import argparse
import hashlib
import json
import os
import platform
import random
import sys
import time
import warnings

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment
from scipy.stats import binomtest, chi2, rankdata, spearmanr

# PyTorch is imported inside the functions, after matplotlib has been used. On Windows/Anaconda the other
# order can load the OpenMP library twice ("OMP: Error #15").
warnings.filterwarnings("ignore", message="ShiftScaleRotate is a special case")

HERE = os.path.dirname(os.path.abspath(__file__))
SPLITS = os.path.join(HERE, "splits.csv")     # the split of the study

SEED = 42
N_FOLDS = 5
INNER_VAL = 0.20          # share of the four training folds that is used for checkpoint selection
EPOCHS = 30
BATCH_SIZE = 4
LR = 2e-5
WEIGHT_DECAY = 0.03
LABEL_SMOOTHING = 0.2
N_BOOT = 10000
AGE_CALIPER = 3           # years, 1:1 age matching
AGE_RANGE = (40, 55)      # years, represented in both groups (one single control is older than 55)
SIMILAR = 0.35            # images with a higher correlation are kept in the same fold

# name in the paper -> (torchvision name, input size in pixels)
MODELS = {
    "B0": ("efficientnet_b0", 224), "B1": ("efficientnet_b1", 240), "B2": ("efficientnet_b2", 260),
    "B3": ("efficientnet_b3", 300), "B4": ("efficientnet_b4", 380), "B5": ("efficientnet_b5", 456),
    "B6": ("efficientnet_b6", 528), "B7": ("efficientnet_b7", 600),
    "V2S": ("efficientnet_v2_s", 384), "V2M": ("efficientnet_v2_m", 480), "V2L": ("efficientnet_v2_l", 480),
}
MAIN = "B6"               # most accurate model of the study; used for the age analysis and the heatmaps


# ------------------------------------------------------------------------------------------------- data
def load_images(data_dir, out):
    """Read metadata.csv, group similar images, and keep the first image of every participant."""
    meta = pd.read_csv(os.path.join(data_dir, "metadata.csv")).sort_values("image_id").reset_index(drop=True)
    small, first, copies, group = [], {}, [], np.arange(len(meta))
    for i, f in enumerate(meta["file"]):
        with Image.open(os.path.join(data_dir, f)) as im:
            h = hashlib.md5(im.convert("RGB").tobytes()).hexdigest()
            g = im.convert("L").resize((128, 96), Image.BILINEAR)
        if h in first:
            copies.append((first[h], i))
        first.setdefault(h, i)
        g = np.asarray(g, np.float32)
        g = g - gaussian_filter(g, 4)                       # remove slow changes in illumination
        g = (g - g.mean()) / (g.std() + 1e-6)
        small.append(np.fft.rfft2(g) / np.sqrt(g.size))
    similar = []                                            # maximum of the normalized cross-correlation
    for i in range(len(meta)):
        for j in range(i + 1, len(meta)):
            c = float(np.fft.irfft2(small[i] * np.conj(small[j]), s=(96, 128)).max())
            if c > SIMILAR and (i, j) not in copies:
                similar.append((i, j, c))
    pairs = [(i, j, 1.0) for i, j in copies] + sorted(similar, key=lambda t: -t[2])
    for i, j, _ in pairs:
        group[group == group[j]] = group[i]
    for ix in meta.groupby("participant_id").indices.values():      # images of one person belong together, too
        for j in ix[1:]:
            group[group == group[j]] = group[ix[0]]
    meta["similar_group"] = group
    df = meta.drop(index=sorted({j for _, j in copies})).drop_duplicates("participant_id")
    kept = set(df.index)
    cross = [t for t in pairs if t[0] in kept and t[1] in kept]
    if pairs:
        pair_figure(cross or pairs, meta, data_dir, os.path.join(out, "similar_pairs.png"))
    print(f"{len(meta)} images, {len(copies)} identical copies removed, one image kept for each of {len(df)} "
          f"participants; {len(cross)} similar pairs between participants")
    return prepare(df)


def prepare(df):
    df = df.reset_index(drop=True)
    df["y"] = (df["group"] == "fecd").astype("int64")       # FECD = 1 = positive class
    return df


def pair_figure(pairs, meta, data_dir, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = int(np.ceil(len(pairs) / 2))
    fig, ax = plt.subplots(n, 4, figsize=(14, 2.9 * n), squeeze=False)
    for a in ax.flat:
        a.axis("off")
    for k, (i, j, c) in enumerate(pairs):
        for m, q in enumerate((i, j)):
            a = ax[k // 2, 2 * (k % 2) + m]
            with Image.open(os.path.join(data_dir, meta["file"][q])) as im:
                a.imshow(np.asarray(im.convert("L")), cmap="gray", vmin=0, vmax=255)
            a.set_title(f"{meta['image_id'][q]}  ({c:.2f})", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def make_splits(y, group):
    """Outer stratified 5-fold split; inner stratified split for checkpoint selection. Groups stay together.

    splits.csv was made with this function. scikit-learn 1.6 and 1.7 give the same split; newer versions shuffle
    differently, so the study data always use the stored file (see get_splits).
    """
    from sklearn.model_selection import StratifiedGroupKFold
    splits, idx = [], np.arange(len(y))
    outer = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED)
    for k, (dev, test) in enumerate(outer.split(idx, y, group)):
        inner = StratifiedGroupKFold(round(1 / INNER_VAL), shuffle=True, random_state=SEED + k)
        tr, va = next(inner.split(dev, y[dev], group[dev]))
        splits.append((dev[tr], dev[va], test))
    return splits


def get_splits(df):
    """The stored split for the participants of the study; a new split for any other dataset."""
    if os.path.isfile(SPLITS):
        s = pd.read_csv(SPLITS)
        if s["participant_id"].tolist() == df["participant_id"].tolist() and s["group"].tolist() == df["group"].tolist():
            print("Using the stored split:", SPLITS)
            return [tuple(np.where(s[f"fold{k + 1}"] == role)[0] for role in ("train", "val", "test"))
                    for k in range(N_FOLDS)]
    print("New dataset: making a new split")
    return make_splits(df["y"].values, df["similar_group"].values)


def split_table(df, splits):
    t = df[["participant_id", "group", "similar_group"]].copy()
    for k, parts in enumerate(splits):
        for role, ix in zip(("train", "val", "test"), parts):
            t.loc[ix, f"fold{k + 1}"] = role
    return t


# ---------------------------------------------------------------------------------------------- training
def build_transforms(seed):
    import albumentations as A
    import cv2
    from albumentations.pytorch import ToTensorV2
    norm = [A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]), ToTensorV2()]
    augment = [                                             # applied in this order, each with its own probability
        A.VerticalFlip(p=0.4),
        A.HorizontalFlip(p=0.4),
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.15, rotate_limit=25,
                           border_mode=cv2.BORDER_REFLECT_101, p=0.3),
        A.ElasticTransform(alpha=1, sigma=50, border_mode=cv2.BORDER_REFLECT_101, p=0.05),
        A.GridDistortion(num_steps=5, distort_limit=0.3, border_mode=cv2.BORDER_REFLECT_101, p=0.05),
    ]
    return A.Compose(augment + norm, seed=seed), A.Compose(norm)


def build_model(name, pretrained=True):
    import torch.nn as nn
    import torchvision.models as tvm

    class Classifier(nn.Module):
        def __init__(self):
            super().__init__()
            base = tvm.get_model(name, weights="IMAGENET1K_V1" if pretrained else None)
            self.features, self.avgpool = base.features, base.avgpool
            self.classifier = nn.Linear(base.classifier[1].in_features, 2)      # 0 = healthy, 1 = FECD

        def head(self, fmap):
            return self.classifier(self.avgpool(fmap).flatten(1))

        def forward(self, x):
            return self.head(self.features(x))

    return Classifier()


def set_seed(s):
    import torch
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.benchmark = False


def predict(model, x, device):
    import torch
    model.eval()
    with torch.no_grad():
        return torch.cat([model(b.to(device)).cpu() for b in x.split(BATCH_SIZE)])


def hirescam(model, x, device):
    """HiResCAM of the predicted class on the last convolutional feature map."""
    import torch
    model.eval()
    maps = []
    for xi in x.split(1):
        with torch.no_grad():
            fmap = model.features(xi.to(device))
        fmap = fmap.detach().requires_grad_(True)
        logits = model.head(fmap)
        grad, = torch.autograd.grad(logits[0, logits[0].argmax()], fmap)
        maps.append(torch.relu((grad * fmap).sum(1))[0].detach().cpu().numpy())
    return np.stack(maps)


def train_model(key, df, splits, args, device):
    import torch
    name, size = MODELS[key]
    size, epochs = (64, 1) if args.smoke else (size, EPOCHS)
    folder = os.path.join(args.out, "predictions")
    paths = [os.path.join(folder, f"{key}_fold{k + 1}.csv") for k in range(N_FOLDS)]
    if all(map(os.path.isfile, paths)):
        print(f"[{key}] already done")
        return
    import albumentations as A
    resize, y, images = A.Resize(height=size, width=size), df["y"].values, []
    for f in df["file"]:
        with Image.open(os.path.join(args.data, f)) as im:
            images.append(resize(image=np.asarray(im.convert("RGB")))["image"])

    for k, (tr, va, te) in enumerate(splits):
        if os.path.isfile(paths[k]):
            continue
        start = time.time()
        set_seed(SEED + k)
        train_tf, eval_tf = build_transforms(SEED + k)
        x_va, x_te = (torch.stack([eval_tf(image=images[i])["image"] for i in ix]) for ix in (va, te))
        y_va = torch.tensor(y[va], dtype=torch.long)
        model = build_model(name, pretrained=not args.smoke).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
        best, best_state, best_epoch = (-1.0, -np.inf), None, 0
        for epoch in range(epochs):
            model.train()
            order = np.random.permutation(tr)
            for b in range(0, len(order), BATCH_SIZE):
                ix = order[b:b + BATCH_SIZE]
                xb = torch.stack([train_tf(image=images[i])["image"] for i in ix]).to(device)
                opt.zero_grad()
                loss_fn(model(xb), torch.tensor(y[ix], dtype=torch.long).to(device)).backward()
                opt.step()
            # checkpoint selection on the inner validation subset: highest accuracy, then lowest loss
            out = predict(model, x_va, device)
            score = ((out.argmax(1) == y_va).float().mean().item(), -loss_fn(out, y_va).item())
            if score > best:
                best, best_epoch = score, epoch + 1
                best_state = {n: t.detach().cpu().clone() for n, t in model.state_dict().items()}
        model.load_state_dict(best_state)

        # the test fold is used once, after the checkpoint has been selected
        prob = torch.softmax(predict(model, x_te, device), 1).numpy()
        res = pd.DataFrame({"participant_id": df["participant_id"].values[te], "fold": k + 1, "y_true": y[te],
                            "p_fecd": prob[:, 1], "y_pred": prob.argmax(1), "confidence": prob.max(1),
                            "best_epoch": best_epoch, "inner_val_acc": best[0]})
        if key == MAIN:
            np.savez_compressed(os.path.join(folder, f"{key}_cam_fold{k + 1}.npz"),
                                ids=np.array(list(res["participant_id"]), dtype="U8"), maps=hirescam(model, x_te, device))
        res.to_csv(paths[k], index=False)
        print(f"[{key}] fold {k + 1}/{N_FOLDS}  train/val/test = {len(tr)}/{len(va)}/{len(te)}  best epoch "
              f"{best_epoch}  test accuracy {(res.y_true == res.y_pred).mean():.4f}  ({time.time() - start:.0f} s)",
              flush=True)
        del model, opt, best_state
        if device.type == "cuda":
            torch.cuda.empty_cache()


def measure_cost(args, device):
    """Parameters, multiply-accumulate operations, single-image inference time, and peak GPU memory."""
    import torch
    path = os.path.join(args.out, "table5_cost.csv")
    if os.path.isfile(path):
        return
    rows, cuda = [], device.type == "cuda"
    for key, (name, size) in MODELS.items():
        size = 64 if args.smoke else size
        model = build_model(name, pretrained=False).to(device).eval()
        macs = [0]

        def count(m, _, out):
            if isinstance(m, torch.nn.Conv2d):
                macs[0] += out.numel() * m.in_channels // m.groups * m.kernel_size[0] * m.kernel_size[1]
            else:
                macs[0] += m.in_features * m.out_features

        hooks = [m.register_forward_hook(count) for m in model.modules()
                 if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear))]
        x = torch.randn(1, 3, size, size, device=device)
        with torch.no_grad():
            model(x)
            for h in hooks:
                h.remove()
            row = {"model": key, "input_px": size, "params_M": sum(p.numel() for p in model.parameters()) / 1e6,
                   "GMACs": macs[0] / 1e9, "latency_ms": np.nan, "peak_mem_MB": np.nan}
            if cuda:
                for _ in range(50):
                    model(x)
                torch.cuda.reset_peak_memory_stats()
                t = []
                for _ in range(200):
                    torch.cuda.synchronize()
                    s = time.perf_counter()
                    model(x)
                    torch.cuda.synchronize()
                    t.append(1000 * (time.perf_counter() - s))
                row["latency_ms"] = float(np.median(t))
                row["peak_mem_MB"] = torch.cuda.max_memory_allocated() / 2 ** 20
        rows.append(row)
        del model
        if cuda:
            torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(path, index=False)


# -------------------------------------------------------------------------------------------- statistics
def auc(y, s):
    n1, n0 = int(y.sum()), int((1 - y).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    return (rankdata(s)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def auc_ci(y, s):
    """95% percentile bootstrap interval; participants are resampled, predictions stay fixed."""
    rng = np.random.default_rng(SEED)
    return np.nanpercentile([auc(y[i], s[i]) for i in rng.integers(0, len(y), (N_BOOT, len(y)))], [2.5, 97.5])


def wilson(k, n, z=1.959963984540054):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def metrics(d):
    t, p = d.y_true.values, d.y_pred.values
    tp, fn = int(((t == 1) & (p == 1)).sum()), int(((t == 1) & (p == 0)).sum())
    fp, tn = int(((t == 0) & (p == 1)).sum()), int(((t == 0) & (p == 0)).sum())
    div = lambda a, b: a / b if b else np.nan
    return dict(tp=tp, fn=fn, fp=fp, tn=tn, accuracy=div(tp + tn, len(t)), precision=div(tp, tp + fp),
                recall=div(tp, tp + fn), specificity=div(tn, tn + fp), f1=div(2 * tp, 2 * tp + fp + fn),
                auc=auc(t, d.p_fecd.values))


def pct(x):
    return "n/a" if not np.isfinite(x) else f"{100 * x:.2f}"


def interval(lo_hi):
    return f"{pct(lo_hi[0])}-{pct(lo_hi[1])}"


def match_by_age(age_f, age_h, caliper=AGE_CALIPER):
    """1:1 matching without replacement: as many pairs as possible, then the smallest age differences."""
    cost = np.abs(age_f[:, None] - age_h[None, :]).astype(float)
    cost[cost > caliper] = 1e6
    r, c = linear_sum_assignment(cost)
    ok = cost[r, c] < 1e6
    return r[ok], c[ok]


def subset_row(name, d):
    q, f, h = metrics(d), d[d.y_true == 1], d[d.y_true == 0]
    return {"participants": name, "n_fecd": len(f), "n_healthy": len(h),
            "age_fecd": f"{f.age.mean():.1f} +/- {f.age.std():.1f}", "age_healthy": f"{h.age.mean():.1f} +/- {h.age.std():.1f}",
            "age_only_auc": pct(auc(d.y_true.values, d.age.values.astype(float))),
            "sensitivity": f"{q['tp']}/{len(f)} ({pct(q['recall'])}%)",
            "specificity": f"{q['tn']}/{len(h)} ({pct(q['specificity'])}%)",
            "auc": pct(q["auc"]), "auc_95ci": interval(auc_ci(d.y_true.values, d.p_fecd.values))}


# ------------------------------------------------------------------------------------- tables and figures
def heatmap_figure(cases, maps, files, data_dir, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ncol = min(4, len(cases))
    nrow = 2 * int(np.ceil(len(cases) / ncol))
    fig, ax = plt.subplots(nrow, ncol, figsize=(4 * ncol, 4.45 * nrow), squeeze=False)
    for a in ax.flat:
        a.axis("off")
    names = {1: "FECD", 0: "healthy"}
    for j, c in enumerate(cases.itertuples()):
        r, k = 2 * (j // ncol), j % ncol
        with Image.open(os.path.join(data_dir, files[c.participant_id])) as im:
            g = np.asarray(im.convert("L").resize((600, 600), Image.BILINEAR))
        m = maps[c.participant_id].astype(np.float32)
        m = np.asarray(Image.fromarray(m / (m.max() + 1e-12)).resize((600, 600), Image.BILINEAR))
        ax[r, k].imshow(g, cmap="gray", vmin=0, vmax=255)
        ax[r, k].set_title(f"Reference label: {names[c.y_true]}", fontsize=13)
        ax[r + 1, k].imshow(g, cmap="gray", vmin=0, vmax=255)
        ax[r + 1, k].imshow(m, cmap="jet", alpha=0.5, vmin=0, vmax=1)
        ax[r + 1, k].set_title(f"Predicted: {names[c.y_pred]}\nConfidence: {100 * c.confidence:.2f}%", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def report(df, args):
    save = lambda rows, name: pd.DataFrame(rows).to_csv(os.path.join(args.out, name), index=False)
    pred, folder = {}, os.path.join(args.out, "predictions")
    for key in MODELS:
        paths = [os.path.join(folder, f"{key}_fold{k + 1}.csv") for k in range(N_FOLDS)]
        if all(map(os.path.isfile, paths)):
            pred[key] = pd.concat(map(pd.read_csv, paths), ignore_index=True)
            assert sorted(pred[key]["participant_id"]) == sorted(df["participant_id"])
    if not pred:
        sys.exit(f"No predictions found in {folder}")

    # Table 2: mean +/- SD over the test folds. Tables 3 and 4: pooled out-of-fold predictions.
    t2, t34 = [], []
    for key, d in pred.items():
        folds = pd.DataFrame([metrics(g) for _, g in d.groupby("fold")])
        t2.append({"model": key, "input_px": MODELS[key][1],
                   **{m: f"{pct(folds[m].mean())} +/- {100 * folds[m].std(ddof=1):.1f}"
                      for m in ("accuracy", "precision", "recall", "specificity", "f1", "auc")}})
        q, n = metrics(d), len(d)
        t34.append({"model": key, "correct": q["tp"] + q["tn"], "n": n, "accuracy": pct(q["accuracy"]),
                    "accuracy_95ci": interval(wilson(q["tp"] + q["tn"], n)), "auc": pct(q["auc"]),
                    "auc_95ci": interval(auc_ci(d.y_true.values, d.p_fecd.values)),
                    "sensitivity": f"{q['tp']}/{q['tp'] + q['fn']} ({pct(q['recall'])}%)",
                    "sensitivity_95ci": interval(wilson(q["tp"], q["tp"] + q["fn"])),
                    "specificity": f"{q['tn']}/{q['tn'] + q['fp']} ({pct(q['specificity'])}%)",
                    "specificity_95ci": interval(wilson(q["tn"], q["tn"] + q["fp"]))})
    save(t2, "table2_fold_means.csv")
    save(t34, "table3_4_pooled.csv")
    print(pd.DataFrame(t34)[["model", "correct", "n", "accuracy", "auc", "sensitivity", "specificity"]].to_string(index=False))

    # paired comparison of the models on the same participants
    if len(pred) > 1:
        ok = pd.DataFrame({k: d.set_index("participant_id").eval("y_true == y_pred").astype(int) for k, d in pred.items()})
        c, k = ok.values, ok.shape[1]
        col, row = c.sum(0), c.sum(1)
        q = (k - 1) * (k * (col ** 2).sum() - col.sum() ** 2) / (k * row.sum() - (row ** 2).sum())
        rows = [{"test": f"Cochran's Q, {k} models", "statistic": round(q, 2), "p": round(chi2.sf(q, k - 1), 3)}]
        for other in ok.columns.drop(MAIN, errors="ignore") if MAIN in ok else []:
            a, b = int((ok[MAIN] > ok[other]).sum()), int((ok[MAIN] < ok[other]).sum())
            rows.append({"test": f"exact McNemar, {MAIN} vs {other}", "statistic": f"{a} vs {b}",
                         "p": round(binomtest(a, a + b).pvalue, 3) if a + b else 1.0})
        save(rows, "model_comparison.csv")

    if MAIN not in pred:
        return
    # Table 6 and further analyses of the main model
    d = pred[MAIN].merge(df[["participant_id", "age", "sex", "similar_group"]], on="participant_id", validate="1:1")
    F, H = d[d.y_true == 1], d[d.y_true == 0]
    lo, hi = AGE_RANGE
    r, c = match_by_age(F.age.values.astype(float), H.age.values.astype(float))
    one = d.sort_values("participant_id").drop_duplicates("similar_group")
    save([subset_row("full cohort", d), subset_row(f"age {lo:g}-{hi:g} years", d[d.age.between(lo, hi)]),
          subset_row("age-matched pairs", pd.concat([F.iloc[r], H.iloc[c]])),
          subset_row("one image per group of similar images", one)], "table6_age_and_similar_images.csv")
    rows = []
    for name, s in (("healthy", H), ("fecd", F)):
        rho, p = spearmanr(s.age, s.p_fecd)
        rows.append({"group": name, "spearman_rho_age_vs_probability": round(rho, 3), "p": round(p, 3)})
    save(rows, "age_correlation.csv")

    # Figures 4 and 5
    cams = [os.path.join(folder, f"{MAIN}_cam_fold{k + 1}.npz") for k in range(N_FOLDS)]
    files = dict(zip(df["participant_id"], df["file"]))
    if not all(map(os.path.isfile, cams)) or not all(os.path.isfile(os.path.join(args.data, f)) for f in files.values()):
        print("Heatmaps or images are not available: figures were not drawn.")
        return
    maps = {}
    for p in cams:
        z = np.load(p)
        maps.update(zip(z["ids"], z["maps"]))
    tp = F[F.y_pred == 1].sort_values("confidence")
    if len(tp) >= 4:                                        # fixed rule: 20th, 40th, 60th, 80th percentile of confidence
        heatmap_figure(tp.iloc[[int(round(q * (len(tp) - 1))) for q in (0.2, 0.4, 0.6, 0.8)]], maps, files, args.data,
                       os.path.join(args.out, "figure4_correct_fecd.png"))
    fn = F[F.y_pred == 0].sort_values("confidence", ascending=False)
    if len(fn):
        heatmap_figure(fn, maps, files, args.data, os.path.join(args.out, "figure5_missed_fecd.png"))


# ------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.join(HERE, "data"), help="folder with metadata.csv and images/")
    ap.add_argument("--out", help="output folder (default: experiments; with --report: results)")
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--report", action="store_true", help="only recompute tables and figures")
    ap.add_argument("--smoke", action="store_true", help="quick test: 64-pixel images, 1 epoch, random weights")
    args = ap.parse_args()
    args.out = args.out or os.path.join(HERE, "results" if args.report else "experiments_smoke" if args.smoke else "experiments")
    split_file = os.path.join(args.out, "splits.csv")       # the split that was used for the results in this folder

    if args.report:
        meta = pd.read_csv(os.path.join(args.data, "metadata.csv")).sort_values("image_id")
        s = pd.read_csv(split_file)[["participant_id", "similar_group"]]
        return report(prepare(meta.drop_duplicates("participant_id").merge(s, on="participant_id", validate="1:1")), args)

    os.makedirs(os.path.join(args.out, "predictions"), exist_ok=True)
    df = load_images(args.data, args.out)
    import albumentations
    import torch
    import torchvision
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Device:", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU")
    splits = get_splits(df)
    table = split_table(df, splits)
    if os.path.isfile(split_file) and not pd.read_csv(split_file).equals(table):
        sys.exit(f"STOP: {args.out} belongs to a different split. Choose another folder with --out.")
    table.to_csv(split_file, index=False)
    with open(os.path.join(args.out, "environment.json"), "w") as f:
        json.dump({"python": platform.python_version(), "torch": torch.__version__, "torchvision": torchvision.__version__,
                   "albumentations": albumentations.__version__, "numpy": np.__version__, "cuda": torch.version.cuda,
                   "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"}, f, indent=1)
    measure_cost(args, device)
    for key in args.models:
        train_model(key, df, splits, args, device)
    report(df, args)
    print("Results:", args.out)


if __name__ == "__main__":
    main()
