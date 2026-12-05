"""How does visual similarity between CIFAR-10 classes affect steering performance?

Reads the outputs of the NA-RFM replication (narfm_cifar10_starter.ipynb, section 5) from
Google Drive and relates two things:

1. Steering errors. For every steering method, a 10 x 10 confusion matrix built from the
   evaluator's per-image predictions, which the replication already saved:
     results/<row>/<class>/metrics.json -> "predictions"        (unguided, rfm_only, na_rfm)
     results/<row>/raw/<class>_mode=diff_*.pt -> "predictions"  (na_only_3, na_only_8)
   No images are generated or re-classified.

2. Visual similarity of the classes in the training data: the Frechet distance between every
   pair of classes, measured
     - in pixel space, from the Gaussian (mean + top-1000 PCA) of each class that noise
       alignment already uses (assets/cifar10_filters/class_k.pt); no GPU needed;
     - in Inception-v3 feature space (--inception), i.e. the FID between two classes of the
       CIFAR-10 training set; a few minutes on a GPU.

It then tests whether classes that look alike are confused more often when steering:
  - pair level: Spearman correlation between distance and symmetric confusion rate over the
    45 class pairs, with a Mantel permutation test (pairs share classes, so the usual
    p-value is too small);
  - nearest-class hits: for how many target classes is the most common wrong label the
    nearest class (chance is about 1 in 9);
  - class level: per-class accuracy against the distance to the nearest class (n = 10);
  - control (--real-control): the evaluator's own confusion matrix on the 10,000 real
    CIFAR-10 test images, to separate steering failures from evaluator confusion.

Usage (Colab, after mounting Drive):
    python similarity_analysis.py --root /content/drive/MyDrive/dsc180_narfm
    python similarity_analysis.py --root /content/drive/MyDrive/dsc180_narfm --inception --real-control

Outputs go to <root>/similarity (or --out): CSV tables; figures as PNG and PDF; and three files
for the LaTeX report: summary_table.tex, per_class_table.tex and report_numbers.tex (macros with
every number the report quotes).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from scipy.stats import rankdata, spearmanr

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
N_CLASSES = len(CLASSES)

# Steering rows of Table 2. Unguided is left out of the analysis: its ten "target classes" share
# the same images (no steering), so its confusion matrix says nothing about the targets.
METHODS = {
    "na_only_3": "NA-only, λ=3",
    "na_only_8": "NA-only, λ=8",
    "rfm_only": "RFM-only",
    "na_rfm": "NA-RFM",
}
MEASURES = {"pixel": "pixel space", "inception": "Inception features"}
EVAL_MODEL = "ahsanjavid/convnext-tiny-finetuned-cifar10"   # the paper's evaluator
# NA-RFM's per-class accuracy in the paper (Wang, Belkin and Wang, 2026, Table 7), for comparison.
PAPER_NARFM_ACC = [95.5, 98.1, 96.2, 97.2, 98.4, 92.1, 94.6, 99.4, 96.9, 97.4]
# Names used in the LaTeX macros of report_numbers.tex (letters only).
TAGS = {"na_only_3": "NAthree", "na_only_8": "NAeight", "rfm_only": "RFMonly", "na_rfm": "NARFM"}
MEASURE_TAGS = {"pixel": "Pix", "inception": "Inc"}

# Chart styling: one sequential hue (blue), text in neutral inks, recessive grid.
BLUE_RAMP = ["#f4f9ff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
MARK = "#257de0"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"
MASK = "#efefef"


# --------------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------------

def to_numpy(x) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def torch_load(path: Path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=False)


def load_predictions(results: Path, row: str) -> dict[int, np.ndarray]:
    """Per-image predicted class (CIFAR-10 index) for every target class of one row."""
    preds = {}
    for k, name in enumerate(CLASSES):
        metrics = results / row / name / "metrics.json"
        found = None
        if metrics.exists():
            found = json.loads(metrics.read_text()).get("predictions")
        if found is None:
            raw = sorted((results / row / "raw").glob(f"{name}_mode=*.pt"))
            if raw:
                found = torch_load(raw[0])["predictions"]
        if found is None:
            raise FileNotFoundError(f"no saved predictions for {row}/{name} under {results / row}")
        preds[k] = to_numpy(found).astype(int).ravel()
    return preds


def confusion_counts(preds: dict[int, np.ndarray]) -> np.ndarray:
    """C[t, p] = number of images steered toward class t that the evaluator calls class p."""
    C = np.zeros((N_CLASSES, N_CLASSES), dtype=int)
    for t, p in preds.items():
        C[t] += np.bincount(p, minlength=N_CLASSES)[:N_CLASSES]
    return C


def load_aucs(concepts: Path) -> np.ndarray | None:
    files = [concepts / f"class_{k}.pt" for k in range(N_CLASSES)]
    if not all(f.exists() for f in files):
        return None
    return np.array([float(torch_load(f)["auc"]) for f in files])


# --------------------------------------------------------------------------------------------
# Visual similarity: Frechet distances between classes
# --------------------------------------------------------------------------------------------

def frechet_lowrank(mu_a, U_a, nu_a, mu_b, U_b, nu_b) -> float:
    """Frechet (2-Wasserstein squared) distance between N(mu_a, U_a diag(nu_a) U_a^T) and
    N(mu_b, U_b diag(nu_b) U_b^T), where U has orthonormal columns.

    tr sqrt(S_a^1/2 S_b S_a^1/2) equals the nuclear norm of diag(sqrt nu_a) U_a^T U_b diag(sqrt nu_b),
    so only a k x k SVD is needed instead of a d x d matrix square root.
    """
    K = (np.sqrt(nu_a)[:, None] * (U_a.T @ U_b)) * np.sqrt(nu_b)[None, :]
    cross = np.linalg.svd(K, compute_uv=False).sum()
    return float(np.sum((mu_a - mu_b) ** 2) + nu_a.sum() + nu_b.sum() - 2.0 * cross)


def frechet_full(mu_a, sqrt_a, cov_a, mu_b, cov_b) -> float:
    """Frechet distance with full covariances; sqrt_a is the PSD square root of cov_a."""
    m = sqrt_a @ cov_b @ sqrt_a
    cross = np.sqrt(np.clip(np.linalg.eigvalsh((m + m.T) / 2), 0, None)).sum()
    return float(np.sum((mu_a - mu_b) ** 2) + np.trace(cov_a) + np.trace(cov_b) - 2.0 * cross)


def psd_sqrt(cov: np.ndarray) -> np.ndarray:
    w, V = np.linalg.eigh(cov)
    return (V * np.sqrt(np.clip(w, 0, None))) @ V.T


def pixel_distances(filters: Path) -> np.ndarray:
    gauss = []
    for k in range(N_CLASSES):
        f = torch_load(filters / f"class_{k}.pt")
        gauss.append((to_numpy(f["mean_patch"]).astype(np.float64).ravel(),
                      to_numpy(f["eigenvectors"]).astype(np.float64),
                      to_numpy(f["eigenvalues"]).astype(np.float64).ravel()))
    D = np.zeros((N_CLASSES, N_CLASSES))
    for a in range(N_CLASSES):
        for b in range(a + 1, N_CLASSES):
            D[a, b] = D[b, a] = frechet_lowrank(*gauss[a], *gauss[b])
    return D


def load_cifar(split: str) -> tuple[np.ndarray, np.ndarray]:
    """CIFAR-10 from Hugging Face, as in the replication notebook: uint8 pixels (N x 32 x 32 x 3)
    and labels."""
    from datasets import load_dataset
    ds = load_dataset("uoft-cs/cifar10", split=split)
    assert ds.features["label"].names == CLASSES
    pixels = np.stack([np.asarray(img.convert("RGB")) for img in ds["img"]])
    return pixels, np.array(ds["label"])


def inception_distances(per_class: int, device: str, batch_size: int) -> np.ndarray:
    import torch
    from pytorch_fid.inception import InceptionV3

    pixels, labels = load_cifar("train")
    model = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(device).eval()
    stats = []
    for k in range(N_CLASSES):
        idx = np.flatnonzero(labels == k)[:per_class]
        x = torch.from_numpy(pixels[idx]).permute(0, 3, 1, 2).float() / 255.0   # N x 3 x 32 x 32, in [0, 1]
        feats = []
        with torch.no_grad():
            for s in range(0, len(x), batch_size):
                feats.append(model(x[s:s + batch_size].to(device))[0].squeeze(-1).squeeze(-1).cpu())
        feats = torch.cat(feats).double().numpy()
        cov = np.cov(feats, rowvar=False)
        stats.append((feats.mean(axis=0), cov))
        print(f"  Inception features, {CLASSES[k]}: {feats.shape}", flush=True)
    del model
    sqrts = [psd_sqrt(cov) for _, cov in stats]
    D = np.zeros((N_CLASSES, N_CLASSES))
    for a in range(N_CLASSES):
        for b in range(a + 1, N_CLASSES):
            D[a, b] = D[b, a] = frechet_full(stats[a][0], sqrts[a], stats[a][1], stats[b][0], stats[b][1])
    return D


def real_test_confusion(device: str, batch_size: int) -> np.ndarray:
    """The evaluator's confusion matrix on the 10,000 real CIFAR-10 test images, with the same
    model, preprocessing and label mapping as the paper's evaluate_hf_convnext."""
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    processor = AutoImageProcessor.from_pretrained(EVAL_MODEL)
    model = AutoModelForImageClassification.from_pretrained(EVAL_MODEL).to(device).eval()
    lookup = {c: i for i, c in enumerate(CLASSES)}
    logit_to_cifar = {}
    for raw, label in (model.config.id2label or {}).items():
        norm = str(label).lower().replace("-", "_").replace(" ", "_")
        if norm in lookup:
            logit_to_cifar[int(raw)] = lookup[norm]
        elif norm.startswith("label_") and norm[6:].isdigit():
            logit_to_cifar.setdefault(int(raw), int(norm[6:]))
    for i in range(N_CLASSES):
        logit_to_cifar.setdefault(i, i)

    pixels, labels = load_cifar("test")
    preds = []
    for s in range(0, len(pixels), batch_size):
        batch = [Image.fromarray(img) for img in pixels[s:s + batch_size]]
        inputs = processor(batch, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = model(**inputs).logits
        preds.extend(logit_to_cifar[int(i)] for i in logits.argmax(dim=-1).cpu().tolist())
    preds = np.array(preds)
    return confusion_counts({k: preds[labels == k] for k in range(N_CLASSES)})


# --------------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------------

IU = np.triu_indices(N_CLASSES, 1)


def rates(C: np.ndarray) -> np.ndarray:
    return C / C.sum(axis=1, keepdims=True)


def symmetric_confusion(C: np.ndarray) -> np.ndarray:
    """Average of P(called b | steered to a) and P(called a | steered to b)."""
    R = rates(C)
    return (R + R.T) / 2


def spearman(x, y) -> float:
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(spearmanr(x, y)[0])


def partial_spearman(x, y, z) -> float:
    """Spearman correlation of x and y after removing the (rank-)linear effect of z."""
    rx, ry, rz = (rankdata(v) for v in (x, y, z))
    A = np.column_stack([np.ones_like(rz), rz])
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    if ex.std() == 0 or ey.std() == 0:
        return float("nan")
    return float(np.corrcoef(ex, ey)[0, 1])


def mantel(D, S, n_perm, rng, control=None) -> tuple[float, float]:
    """Spearman correlation between the upper triangles of D and S, and a one-sided permutation
    p-value for the hypothesis 'closer classes are confused more' (correlation < 0). Class labels
    of D are permuted (rows and columns together), which keeps the dependence between pairs that
    share a class. With control, the statistic is the partial correlation given control."""
    def stat(Dm):
        if control is None:
            return spearman(Dm[IU], S[IU])
        return partial_spearman(Dm[IU], S[IU], control[IU])

    obs = stat(D)
    if np.isnan(obs):
        return obs, float("nan")
    hits = 0
    for _ in range(n_perm):
        p = rng.permutation(N_CLASSES)
        if stat(D[np.ix_(p, p)]) <= obs:
            hits += 1
    return obs, (hits + 1) / (n_perm + 1)


def nearest(D: np.ndarray) -> np.ndarray:
    Dm = D + np.diag(np.full(N_CLASSES, np.inf))
    return Dm.argmin(axis=1)


def nearest_hits(C: np.ndarray, D: np.ndarray) -> tuple[int, int, float]:
    """For each target class with at least one error: is the nearest class among the most common
    wrong labels? Returns (hits, classes with errors, hits expected by chance)."""
    nn = nearest(D)
    hits = considered = 0
    expected = 0.0
    for t in range(N_CLASSES):
        wrong = C[t].astype(float)
        wrong[t] = -1
        if wrong.max() <= 0:
            continue
        top = np.flatnonzero(wrong == wrong.max())
        considered += 1
        hits += int(nn[t] in top)
        expected += len(top) / (N_CLASSES - 1)
    return hits, considered, expected


# --------------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------------

def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.edgecolor": "#b3b3b3", "axes.spines.top": False, "axes.spines.right": False,
        "savefig.dpi": 200, "savefig.bbox": "tight",
    })
    return plt


def blue_cmap(reverse=False):
    from matplotlib.colors import LinearSegmentedColormap
    ramp = BLUE_RAMP[::-1] if reverse else BLUE_RAMP
    cmap = LinearSegmentedColormap.from_list("blue", ramp)
    cmap.set_bad(MASK)
    return cmap


def label_points(ax, xs, ys, texts, fontsize=6.5, color=INK):
    """Direct labels beside points. Each label moves to the other side, or down or up in small
    steps, until its box clears the plot frame, the labels already placed and every other point.
    Call after tight_layout."""
    renderer = ax.figure.canvas.get_renderer()
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    pts = ax.transData.transform(np.column_stack([xs, ys]))
    to_frac = ax.transAxes.inverted()
    fx, fy = to_frac.transform(pts).T
    placed = []
    frame = ax.get_window_extent(renderer)

    def clashes(bb, own) -> int:
        n = int(bb.x0 < frame.x0 or bb.x1 > frame.x1 or bb.y0 < frame.y0 or bb.y1 > frame.y1) * 100
        n += sum(bb.overlaps(o) for o in placed) * 10
        n += sum(k != own and bb.x0 - 4 < px < bb.x1 + 4 and bb.y0 - 4 < py < bb.y1 + 4
                 for k, (px, py) in enumerate(pts))
        return n

    def text_box(i, right, step):
        lx = fx[i] + (0.025 if right else -0.025)
        ly = fy[i] - 0.06 * step
        t = ax.text(lx, ly, texts[i], transform=ax.transAxes, ha="left" if right else "right",
                    va="center", fontsize=fontsize)
        bb = t.get_window_extent(renderer).expanded(1.04, 1.12)
        t.remove()
        return bb, lx, ly

    for i in np.argsort(-fy):
        prefer = fx[i] < 0.72
        candidates = [(prefer, 0), (not prefer, 0)] + [(side, sign * k) for k in range(1, 13)
                                                       for sign in (1, -1) for side in (prefer, not prefer)]
        best = None
        for right, step in candidates:
            bb, lx, ly = text_box(i, right, step)
            score = clashes(bb, i)
            if best is None or score < best[0]:
                best = (score, right, step, lx, ly, bb)
            if score == 0:
                break
        _, right, step, lx, ly, bb = best
        ax.annotate(texts[i], (xs[i], ys[i]), xytext=(lx, ly), textcoords="axes fraction",
                    ha="left" if right else "right", va="center", fontsize=fontsize, color=color,
                    arrowprops=dict(arrowstyle="-", color="#b3b3b3", lw=0.6, shrinkA=0, shrinkB=3)
                    if step else None)
        placed.append(bb)


def save(fig, out: Path, name: str):
    fig.savefig(out / f"{name}.png")
    fig.savefig(out / f"{name}.pdf")


def plot_distances(plt, dists: dict, order, out: Path):
    names = [CLASSES[i] for i in order]
    fig, axes = plt.subplots(1, len(dists), figsize=(3.6 * len(dists), 3.4), squeeze=False)
    for ax, (measure, D) in zip(axes[0], dists.items()):
        M = D[np.ix_(order, order)].astype(float)
        np.fill_diagonal(M, np.nan)
        lo, hi = np.nanmin(M), np.nanmax(M)
        im = ax.imshow(M, cmap=blue_cmap(reverse=True), vmin=lo, vmax=hi)   # darker = more similar
        nn = nearest(D)
        pos = {c: i for i, c in enumerate(order)}
        for i in range(N_CLASSES):
            for j in range(N_CLASSES):
                if i == j:
                    continue
                dark = (hi - M[i, j]) / (hi - lo) > 0.55
                ax.text(j, i, f"{M[i, j]:.0f}" if hi >= 100 else f"{M[i, j]:.1f}", ha="center",
                        va="center", fontsize=5.5, color="white" if dark else INK)
            j = pos[nn[order[i]]]
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=1.2))
        ax.set_xticks(range(N_CLASSES), names, rotation=60, ha="right")
        ax.set_yticks(range(N_CLASSES), names)
        ax.set_title(f"Fréchet distance, {MEASURES[measure]}")
        for s in ax.spines.values():
            s.set_visible(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.ax.tick_params(labelsize=7)
        cb.set_label("distance (darker = more similar)", fontsize=7.5)
    fig.text(0.0, -0.04, "Outlined cell: each row's nearest class.", fontsize=7.5, color=INK_2)
    fig.tight_layout()
    save(fig, out, "class_similarity")
    plt.close(fig)


def plot_confusions(plt, confusions: dict, order, out: Path, real: np.ndarray | None):
    panels = dict(confusions)
    if real is not None:
        panels["real_test"] = real
    labels = {**METHODS, "real_test": "Evaluator on real test images"}
    n = len(panels)
    cols = 2 if n <= 4 else 3
    rows = int(np.ceil(n / cols))
    from matplotlib.colors import PowerNorm
    names = [CLASSES[i] for i in order]
    vmax = max(100 * (rates(C)[~np.eye(N_CLASSES, dtype=bool)]).max() for C in panels.values())
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.4 * rows), squeeze=False)
    for ax, (key, C) in zip(axes.flat, panels.items()):
        R = 100 * rates(C)[np.ix_(order, order)]
        acc = np.diag(R).copy()
        M = R.copy()
        np.fill_diagonal(M, np.nan)
        im = ax.imshow(M, cmap=blue_cmap(), norm=PowerNorm(0.5, vmin=0, vmax=vmax))
        for i in range(N_CLASSES):
            ax.text(i, i, f"{acc[i]:.0f}", ha="center", va="center", fontsize=6, color=INK_2)
            for j in range(N_CLASSES):
                if i != j and M[i, j] >= 1:
                    ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=6,
                            color="white" if np.sqrt(M[i, j] / vmax) > 0.6 else INK)
        ax.set_xticks(range(N_CLASSES), names, rotation=60, ha="right")
        ax.set_yticks(range(N_CLASSES), names)
        ax.set_xlabel("evaluator's label")
        ax.set_ylabel("target class" if key != "real_test" else "true class")
        ax.set_title(f"{labels[key]} (accuracy {np.trace(C) / C.sum() * 100:.1f}%)")
        for s in ax.spines.values():
            s.set_visible(False)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.tight_layout()
    cb = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.025, pad=0.02)
    cb.set_label("% of the target's images (off-diagonal; square-root scale)", fontsize=7.5)
    cb.ax.tick_params(labelsize=7)
    fig.text(0.0, -0.02, "Gray diagonal: per-class accuracy (%). Off-diagonal cells under 1% are not labeled.",
             fontsize=7.5, color=INK_2)
    save(fig, out, "confusion_matrices")
    plt.close(fig)


def plot_pairs(plt, D: np.ndarray, measure: str, confusions: dict, stats: pd.DataFrame, out: Path):
    n = len(confusions)
    fig, axes = plt.subplots(1, n, figsize=(2.75 * n, 2.9), squeeze=False, sharex=True)
    x = D[IU]
    for ax, (key, C) in zip(axes[0], confusions.items()):
        y = 100 * symmetric_confusion(C)[IU]
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.scatter(x, y, s=36, color=MARK, edgecolor="white", linewidth=0.8, zorder=3)
        ax.set_ylim(bottom=0, top=max(y.max() * 1.08, 1))
        row = stats[(stats.method == key) & (stats.measure == measure)].iloc[0]
        ptxt = "p < 0.001" if row.pair_mantel_p < 0.001 else f"p = {row.pair_mantel_p:.3f}"
        ax.set_title(f"{METHODS[key]}\nρ = {row.pair_spearman:.2f}, Mantel {ptxt}", fontsize=8.5)
        ax.set_xlabel(f"Fréchet distance ({MEASURES[measure]})")
    axes[0][0].set_ylabel("confusion between the pair (%)")
    fig.tight_layout()
    for ax, C in zip(axes[0], confusions.values()):
        y = 100 * symmetric_confusion(C)[IU]
        top = [t for t in np.argsort(-y)[:3] if y[t] > 0]
        label_points(ax, x[top], y[top], [f"{CLASSES[IU[0][t]]}–{CLASSES[IU[1][t]]}" for t in top])
    save(fig, out, f"distance_vs_confusion_{measure}")
    plt.close(fig)


def plot_classes(plt, D: np.ndarray, measure: str, confusions: dict, out: Path):
    n = len(confusions)
    fig, axes = plt.subplots(1, n, figsize=(2.75 * n, 2.9), squeeze=False, sharex=True)
    d_nn = D[np.arange(N_CLASSES), nearest(D)]
    for ax, (key, C) in zip(axes[0], confusions.items()):
        acc = 100 * np.diag(rates(C))
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.scatter(d_nn, acc, s=36, color=MARK, edgecolor="white", linewidth=0.8, zorder=3)
        ax.set_title(f"{METHODS[key]}\nρ = {spearman(d_nn, acc):.2f} (n = 10)", fontsize=8.5)
        ax.set_xlabel(f"distance to nearest class\n({MEASURES[measure]})")
    axes[0][0].set_ylabel("steering accuracy (%)")
    fig.tight_layout()
    for ax, C in zip(axes[0], confusions.values()):
        label_points(ax, d_nn, 100 * np.diag(rates(C)), CLASSES, fontsize=6, color=INK_2)
    save(fig, out, f"accuracy_vs_nearest_{measure}")
    plt.close(fig)


# --------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------

def latex_summary(stats: pd.DataFrame) -> str:
    lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Method & Similarity & $\rho_{\mathrm{pairs}}$ & Mantel $p$ & Nearest-class hits & $\rho_{\mathrm{classes}}$ \\",
             r"\midrule"]
    for _, r in stats.iterrows():
        method = re.sub(r"λ=(\d+)", r"$\\lambda = \1$", METHODS[r.method])
        lines.append(f"{method} & {MEASURES[r.measure]} & "
                     f"${r.pair_spearman:.2f}$ & {'$<$0.001' if r.pair_mantel_p < 0.001 else f'{r.pair_mantel_p:.3f}'} & "
                     f"{int(r.nn_hits)}/{int(r.nn_considered)} (chance {r.nn_expected:.1f}) & "
                     f"${r.class_spearman:.2f}$ \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def fmt_rho(x) -> str:
    return r"n/a" if x is None or np.isnan(x) else rf"\ensuremath{{{x:.2f}}}"


def fmt_p(p) -> str:
    """A p-value with its relation, for 'Mantel $p$~\\MantelP...': '= 0.012' or '< 0.001'."""
    if p is None or np.isnan(p):
        return "n/a"
    return r"\ensuremath{< 0.001}" if p < 0.001 else rf"\ensuremath{{= {p:.3f}}}"


def latex_numbers(stats, dists, confusions, real, aucs, pairs, primary) -> str:
    """\\def macros with every number the report quotes, so the report fills in when this file is
    uploaded next to it. Primary-measure macros have no measure suffix."""
    defs = {"SimMeasure": MEASURES[primary]}
    for row, C in confusions.items():
        t = TAGS[row]
        defs[f"Acc{t}"] = f"{np.trace(C) / C.sum() * 100:.1f}\\%"
        for measure in dists:
            r = stats[(stats.method == row) & (stats.measure == measure)].iloc[0]
            suffix = "" if measure == primary else MEASURE_TAGS[measure]
            names = [suffix] if suffix else ["", MEASURE_TAGS[measure]]
            for sfx in names:
                defs[f"RhoPair{t}{sfx}"] = fmt_rho(r.pair_spearman)
                defs[f"MantelP{t}{sfx}"] = fmt_p(r.pair_mantel_p)
                defs[f"Hits{t}{sfx}"] = f"{int(r.nn_hits)} of {int(r.nn_considered)}"
                defs[f"HitsChance{t}{sfx}"] = f"{r.nn_expected:.1f}"
                defs[f"RhoClass{t}{sfx}"] = fmt_rho(r.class_spearman)
                if real is not None:
                    defs[f"RhoSteerReal{t}{sfx}"] = fmt_rho(r.steer_vs_real_spearman)
                    defs[f"PartialRho{t}{sfx}"] = fmt_rho(r.pair_partial_given_real)
                    defs[f"PartialP{t}{sfx}"] = fmt_p(r.pair_partial_mantel_p)
        if aucs is not None:
            defs[f"RhoAUC{t}"] = fmt_rho(spearman(aucs, np.diag(rates(C))))
    near = pairs.sort_values(f"distance_{primary}").head(3)
    names = [f"{a}--{b}" for a, b in zip(near.class_a, near.class_b)]
    defs["NearestPairs"] = f"{names[0]}, {names[1]} and {names[2]}"
    nn = nearest(dists[primary])
    C = confusions["na_rfm"]
    for k, name in enumerate(CLASSES):
        cap = name.capitalize()
        defs[f"Nearest{cap}"] = CLASSES[nn[k]]
        wrong = C[k].astype(float)
        wrong[k] = -1
        j = int(wrong.argmax())
        defs[f"TopWrong{cap}"] = CLASSES[j] if wrong[j] > 0 else "none"
        defs[f"TopWrong{cap}Pct"] = f"{100 * C[k, j] / C[k].sum():.1f}\\%" if wrong[j] > 0 else "0\\%"
        defs[f"Err{cap}"] = f"{100 - 100 * C[k, k] / C[k].sum():.1f}\\%"
    if real is not None:
        defs["EvalRealAcc"] = f"{np.trace(real) / real.sum() * 100:.1f}\\%"
        r = stats[(stats.method == "real_test") & (stats.measure == primary)].iloc[0]
        defs["RhoPairReal"] = fmt_rho(r.pair_spearman)
        defs["MantelPReal"] = fmt_p(r.pair_mantel_p)
    lines = ["% Written by similarity_analysis.py: the numbers quoted in the report."]
    lines += [f"\\def\\{k}{{{v}}}" for k, v in defs.items()]
    return "\n".join(lines) + "\n"


def per_class_table(confusions, dists, aucs, primary) -> str:
    """Per-class accuracy of every steering row next to the paper's NA-RFM numbers (booktabs tabular)."""
    nn = nearest(dists[primary])
    acc = {row: 100 * np.diag(rates(C)) for row, C in confusions.items()}
    C = confusions["na_rfm"]
    lines = [r"\begin{tabular}{lrrrrrrll}", r"\toprule",
             r" & & \multicolumn{4}{c}{Ours: accuracy (\%)} & Paper & & \\",
             r"\cmidrule(lr){3-6}",
             r"Class & RFM AUC & NA, $\lambda{=}3$ & NA, $\lambda{=}8$ & RFM-only & NA-RFM & NA-RFM "
             r"& Nearest class & NA-RFM's top wrong label (\%) \\", r"\midrule"]
    for k, name in enumerate(CLASSES):
        wrong = C[k].astype(float)
        wrong[k] = -1
        j = int(wrong.argmax())
        top = f"{CLASSES[j]} ({100 * C[k, j] / C[k].sum():.1f})" if wrong[j] > 0 else "--"
        auc = f"{aucs[k]:.3f}" if aucs is not None else "--"
        cells = " & ".join(f"{acc[row][k]:.1f}" for row in METHODS)
        lines.append(f"{name} & {auc} & {cells} & {PAPER_NARFM_ACC[k]:.1f} & {CLASSES[nn[k]]} & {top} \\\\")
    auc_mean = f"{np.mean(aucs):.3f}" if aucs is not None else "--"
    means = " & ".join(f"{acc[row].mean():.1f}" for row in METHODS)
    lines += [r"\midrule", f"mean & {auc_mean} & {means} & {np.mean(PAPER_NARFM_ACC):.1f} & & \\\\",
              r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, required=True,
                    help="folder with results/ and assets/, e.g. /content/drive/MyDrive/dsc180_narfm")
    ap.add_argument("--out", type=Path, help="output folder (default: <root>/similarity)")
    ap.add_argument("--inception", action="store_true", help="also measure similarity in Inception features (GPU)")
    ap.add_argument("--per-class", type=int, default=5000, help="training images per class for Inception")
    ap.add_argument("--real-control", action="store_true", help="evaluator confusion on real test images (GPU)")
    ap.add_argument("--recompute", action="store_true", help="ignore cached distance/confusion CSVs")
    ap.add_argument("--permutations", type=int, default=9999)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=250)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    results = args.root / "results"
    filters = args.root / "assets" / "cifar10_filters"
    concepts = args.root / "assets" / "cifar10_concepts"
    out = args.out or args.root / "similarity"
    out.mkdir(parents=True, exist_ok=True)
    if args.device is None:
        try:
            import torch
            args.device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            args.device = "cpu"
    rng = np.random.default_rng(args.seed)

    def cached_matrix(name, compute):
        path = out / f"{name}.csv"
        if path.exists() and not args.recompute:
            print(f"Using cached {path.name}")
            return pd.read_csv(path, index_col=0).loc[CLASSES, CLASSES].to_numpy()
        M = compute()
        pd.DataFrame(M, index=CLASSES, columns=CLASSES).to_csv(path)
        return M

    # 1. Steering confusion matrices
    print("Loading saved predictions")
    confusions = {}
    for row in METHODS:
        C = confusion_counts(load_predictions(results, row))
        confusions[row] = C
        pd.DataFrame(C, index=CLASSES, columns=CLASSES).to_csv(out / f"confusion_{row}.csv")
        print(f"  {METHODS[row]:<14} accuracy {np.trace(C) / C.sum() * 100:5.1f}%  "
              f"({C.sum(axis=1).min()}-{C.sum(axis=1).max()} images per class)")

    # 2. Similarity of the classes in the training data
    print("Frechet distances between classes, pixel space")
    dists = {"pixel": cached_matrix("class_distances_pixel", lambda: pixel_distances(filters))}
    if args.inception:
        print("Frechet distances between classes, Inception features")
        dists["inception"] = cached_matrix(
            "class_distances_inception", lambda: inception_distances(args.per_class, args.device, args.batch_size))

    real = None
    if args.real_control:
        print("Evaluator on the real CIFAR-10 test set")
        real = cached_matrix("confusion_real_test",
                             lambda: real_test_confusion(args.device, args.batch_size)).astype(int)
        print(f"  evaluator accuracy on real test images: {np.trace(real) / real.sum() * 100:.1f}%")

    # 3. Statistics
    print("Statistics")
    stat_rows, pair_rows = [], []
    for measure, D in dists.items():
        for row, C in confusions.items():
            S = symmetric_confusion(C)
            rho, p = mantel(D, S, args.permutations, rng)
            hits, considered, expected = nearest_hits(C, D)
            d_nn = D[np.arange(N_CLASSES), nearest(D)]
            entry = {"method": row, "measure": measure, "pair_spearman": rho, "pair_mantel_p": p,
                     "nn_hits": hits, "nn_considered": considered, "nn_expected": expected,
                     "class_spearman": spearman(d_nn, np.diag(rates(C)))}
            if real is not None:
                Sr = symmetric_confusion(real)
                entry["steer_vs_real_spearman"] = spearman(S[IU], Sr[IU])
                entry["pair_partial_given_real"], entry["pair_partial_mantel_p"] = mantel(
                    D, S, args.permutations, rng, control=Sr)
            stat_rows.append(entry)
        if real is not None:
            rho, p = mantel(D, symmetric_confusion(real), args.permutations, rng)
            stat_rows.append({"method": "real_test", "measure": measure, "pair_spearman": rho, "pair_mantel_p": p})
    stats = pd.DataFrame(stat_rows)
    stats.to_csv(out / "summary.csv", index=False)
    (out / "summary_table.tex").write_text(latex_summary(stats[stats.method.isin(list(METHODS))]))

    for a, b in zip(*IU):
        entry = {"class_a": CLASSES[a], "class_b": CLASSES[b]}
        for measure, D in dists.items():
            entry[f"distance_{measure}"] = D[a, b]
        for row, C in confusions.items():
            entry[f"confusion_{row}_%"] = 100 * symmetric_confusion(C)[a, b]
        if real is not None:
            entry["confusion_real_test_%"] = 100 * symmetric_confusion(real)[a, b]
        pair_rows.append(entry)
    pairs = pd.DataFrame(pair_rows).sort_values(f"distance_{list(dists)[-1]}")
    pairs.to_csv(out / "pair_level.csv", index=False)

    aucs = load_aucs(concepts)
    per_class = pd.DataFrame({"class": CLASSES})
    if aucs is not None:
        per_class["rfm_auc"] = aucs
    for measure, D in dists.items():
        nn = nearest(D)
        per_class[f"nearest_{measure}"] = [CLASSES[j] for j in nn]
        per_class[f"nearest_distance_{measure}"] = D[np.arange(N_CLASSES), nn]
    for row, C in confusions.items():
        per_class[f"accuracy_{row}_%"] = 100 * np.diag(rates(C))
        wrong = C.astype(float).copy()
        np.fill_diagonal(wrong, -1)
        per_class[f"top_wrong_{row}"] = [CLASSES[j] if wrong[t, j] > 0 else "-" for t, j in enumerate(wrong.argmax(1))]
    if real is not None:
        per_class["evaluator_real_accuracy_%"] = 100 * np.diag(rates(real))
    per_class.to_csv(out / "per_class.csv", index=False)
    primary = list(dists)[-1]
    (out / "per_class_table.tex").write_text(per_class_table(confusions, dists, aucs, primary))
    (out / "report_numbers.tex").write_text(latex_numbers(stats, dists, confusions, real, aucs, pairs, primary))

    # 4. Figures (class order from hierarchical clustering of the last similarity measure)
    plt = setup_matplotlib()
    D_order = dists[list(dists)[-1]]
    order = leaves_list(linkage(squareform(D_order, checks=False), method="average"))
    plot_distances(plt, dists, order, out)
    plot_confusions(plt, confusions, order, out, real)
    for measure, D in dists.items():
        plot_pairs(plt, D, measure, confusions, stats, out)
        plot_classes(plt, D, measure, confusions, out)
    for name in ("distance_vs_confusion", "accuracy_vs_nearest"):   # the report's copies: primary measure
        for ext in ("png", "pdf"):
            shutil.copyfile(out / f"{name}_{primary}.{ext}", out / f"{name}.{ext}")

    # 5. Printed summary
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 30)
    print("\nPer class:")
    print(per_class.round(3).to_string(index=False))
    print("\nNearest pairs:")
    print(pairs.head(8).round(2).to_string(index=False))
    print("\nSummary (pair_spearman < 0 means closer classes are confused more):")
    print(stats.round(3).to_string(index=False))
    if aucs is not None:
        for row, C in confusions.items():
            print(f"  accuracy vs RFM AUC, {METHODS[row]}: Spearman {spearman(aucs, np.diag(rates(C))):.2f}")
    print(f"\nWrote tables and figures to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
