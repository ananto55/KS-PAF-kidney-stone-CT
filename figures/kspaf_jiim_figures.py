from __future__ import annotations

import json
import os
import string
import sys
import warnings
from pathlib import Path

import matplotlib
if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

warnings.filterwarnings("ignore", category=UserWarning)

# style
MM = 1 / 25.4
SINGLE, ONEHALF, DOUBLE = 84 * MM, 129 * MM, 174 * MM

C = dict(proposed="#C8553D", baseline="#0F5F8C", ablation="#8E6BB0", nonstone="#0F5F8C",
         stone="#C8553D", accent2="#2A9D8F", accent3="#D9A441", neutral="#6B6B6B",
         light="#BDBDBD", ink="#222222")
CLASS_C = {0: C["nonstone"], 1: C["stone"]}
CLASS_N = {0: "Non-stone", 1: "Stone"}
SITE_ORDER = ["FA", "ME", "RA"]
SITE_LONG = {"FA": "Faruq", "ME": "Mercy", "RA": "Rania"}

RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 8, "axes.titleweight": "normal", "axes.titlelocation": "left",
    "axes.titlepad": 4, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7, "mathtext.default": "regular", "pdf.fonttype": 42, "ps.fonttype": 42,
    "lines.linewidth": 1.2, "lines.markersize": 3.5, "lines.markeredgewidth": 0.6, "patch.linewidth": 0.5,
    "errorbar.capsize": 2, "axes.linewidth": 0.6, "axes.edgecolor": "#333333", "axes.labelcolor": "#222222",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "axes.axisbelow": True, "grid.color": "#E3E3E3", "grid.linewidth": 0.4,
    "axes.prop_cycle": matplotlib.cycler(color=["#0F5F8C", "#C8553D", "#2A9D8F", "#8E6BB0", "#D9A441", "#6B6B6B"]),
    "xtick.color": "#333333", "ytick.color": "#333333", "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "legend.frameon": False, "legend.handlelength": 1.6, "legend.handletextpad": 0.5,
    "legend.borderaxespad": 0.3, "legend.labelspacing": 0.3, "legend.columnspacing": 1.0,
    "image.interpolation": "nearest", "figure.dpi": 150, "figure.facecolor": "white",
    "figure.constrained_layout.use": True, "figure.constrained_layout.h_pad": 0.02,
    "figure.constrained_layout.w_pad": 0.02, "savefig.dpi": 600, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02, "savefig.facecolor": "white",
}


def letters(axes, start=0, x=-0.02, y=1.02):
    for k, ax in enumerate(np.atleast_1d(axes).ravel()):
        ax.text(x, y, string.ascii_lowercase[start + k], transform=ax.transAxes, fontsize=9,
                fontweight="bold", ha="right", va="bottom", color=C["ink"])


def parse_ci(s):
    try:
        a, b = str(s).strip("[] ").split(",")
        return float(a), float(b)
    except Exception:
        return np.nan, np.nan


def xgrid(ax):
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def cluster_boot(values, clusters, n_boot=2000, seed=0):
    values = np.asarray(values, float)
    clusters = np.asarray(clusters)
    ids, inv = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inv, weights=values, minlength=len(ids))
    cnts = np.bincount(inv, minlength=len(ids)).astype(float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(ids), size=(n_boot, len(ids)))
    boot = sums[pick].sum(1) / cnts[pick].sum(1)
    return values.mean(), np.quantile(boot, 0.025), np.quantile(boot, 0.975)


def _auc(y, s):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, s)


def _roc(y, s):
    from sklearn.metrics import roc_curve
    f, t, _ = roc_curve(y, s)
    return f, t


# loader
class Store:
    def __init__(self, res_dir, meta_dir=None):
        self.res = Path(res_dir)
        self.meta = Path(meta_dir) if meta_dir else self.res.parent / "Metadata"
        self.fd = self.res / "figdata"

    def table(self, tag):
        p = self.res / f"Table_{tag}_kspaf_v23.csv"
        return pd.read_csv(p) if p.exists() else None

    def csv(self, name, where="res"):
        base = {"res": self.res, "meta": self.meta, "fd": self.fd}[where]
        p = base / name
        return pd.read_csv(p) if p.exists() else None

    def npy(self, name):
        p = self.fd / name
        return np.load(p, allow_pickle=False) if p.exists() else None

    def json(self, name, where="fd"):
        base = {"res": self.res, "fd": self.fd}[where]
        p = base / name
        return json.loads(p.read_text()) if p.exists() else None

    def save_table(self, df, name):
        """Supplementary tables computed while drawing go to <out>/tables/."""
        if getattr(self, "tables", None) is not None:
            self.tables.mkdir(parents=True, exist_ok=True)
            df.to_csv(self.tables / name, index=False)


class Skip(Exception):
    pass


def need(x, what):
    if x is None or (hasattr(x, "__len__") and len(x) == 0):
        raise Skip(f"missing {what}")
    return x


# figures
def fig_cohort(S):
    m = need(S.csv("metadata_clusters.csv", "meta"), "Metadata/metadata_clusters.csv")
    p = m.groupby("Patient_ID").agg(y=("Target", "first"), site=("Hospital", "first"),
                                    n=("Filename", "size")).reset_index()
    fig, ax = plt.subplots(1, 3, figsize=(DOUBLE, 2.15), gridspec_kw={"width_ratios": [1, 1.25, 1]})
    x = np.arange(len(SITE_ORDER))
    for k, yv in enumerate((0, 1)):
        cnt = [((p.site == s) & (p.y == yv)).sum() for s in SITE_ORDER]
        ax[0].bar(x + (k - 0.5) * 0.38, cnt, 0.36, color=CLASS_C[yv], label=CLASS_N[yv])
        for xi, c in zip(x, cnt):
            ax[0].text(xi + (k - 0.5) * 0.38, c + 1, str(c), ha="center", va="bottom", fontsize=7)
    ax[0].set_xticks(x, [SITE_LONG[s] for s in SITE_ORDER])
    ax[0].set_ylabel("Patients")
    ax[0].legend(loc="upper left")
    ax[0].set_ylim(0, max(p.groupby(["site", "y"]).size()) * 1.18)
    bins = np.arange(0, p.n.max() + 5, 5)
    for yv in (0, 1):
        ax[1].hist(p.n[p.y == yv], bins=bins, color=CLASS_C[yv], alpha=0.55 if yv == 0 else 0.6,
                   label=CLASS_N[yv], edgecolor="white", linewidth=0.4)
    ax[1].set_xlabel("Slices per patient")
    ax[1].set_ylabel("Patients")
    ax[1].legend(loc="upper right")
    data = [p.n[p.site == s].values for s in SITE_ORDER]
    bp = ax[2].boxplot(data, widths=0.5, patch_artist=True, showfliers=False,
                       medianprops=dict(color=C["ink"], lw=1.0), whiskerprops=dict(lw=0.6),
                       capprops=dict(lw=0.6), boxprops=dict(lw=0.6))
    for b in bp["boxes"]:
        b.set_facecolor("#DCE7EF")
    rng = np.random.default_rng(0)
    for i, d in enumerate(data):
        ax[2].scatter(i + 1 + rng.uniform(-0.15, 0.15, len(d)), d, s=4, color=C["baseline"], alpha=0.5, lw=0)
    ax[2].set_xticks([1, 2, 3], [SITE_LONG[s] for s in SITE_ORDER])
    ax[2].set_ylabel("Slices per patient")
    letters(ax)
    cap = (f"Analysis cohort ({p.Patient_ID.nunique()} patients, {len(m):,} slices after excluding "
           f"label-conflict images). (a) Patients per acquisition site and class. (b) Slices per patient "
           f"by class. (c) Slices per patient by site; boxes show median and interquartile range, points "
           f"are patients. Slice count differs about five-fold between sites, which motivates "
           f"length-normalised fusion.")
    return fig, cap


def crop_window(imgs, margin=0.04, thr=40, frac=0.03):
    st = np.asarray(imgs, dtype=float)
    st = st[None] if st.ndim == 2 else st
    if st.max() <= 1.0:
        st = st * 255
    h, w = st.shape[1:3]
    m = (st > thr).any(0)
    rows = np.where(m.sum(1) > frac * w)[0]
    cols = np.where(m.sum(0) > frac * h)[0]
    if len(rows) < 10 or len(cols) < 10:
        return None
    cy, cx = (rows[0] + rows[-1]) / 2, (cols[0] + cols[-1]) / 2
    half = min(max(rows[-1] - rows[0], cols[-1] - cols[0]) / 2 * (1 + 2 * margin), min(h, w) / 2)
    sz = int(2 * half)
    y0 = int(np.clip(cy - half, 0, h - sz)); x0 = int(np.clip(cx - half, 0, w - sz))
    return y0, x0, sz


def apply_window(img, win):
    if win is None:
        return img
    y0, x0, sz = win
    return np.asarray(img)[y0:y0 + sz, x0:x0 + sz]


def body_crop(imgs, **kw):
    win = crop_window(imgs, **kw)
    imgs = np.asarray(imgs)
    if imgs.ndim == 2:
        return apply_window(imgs, win)
    return np.stack([apply_window(a, win) for a in imgs])


def fig_samples(S):
    imgs = need(S.npy("samples_img.npy"), "Results/figdata/samples_img.npy (v2.3.10)")
    info = need(S.csv("samples.csv", "fd"), "Results/figdata/samples.csv")
    n = len(info) // 2
    fig, ax = plt.subplots(2, n, figsize=(DOUBLE, DOUBLE / n * 2 * 1.04), gridspec_kw=dict(wspace=0.02, hspace=0.02))
    for r, yv in enumerate((1, 0)):
        rows = info[info.y == yv].index[:n]
        for c, k in enumerate(rows):
            a = ax[r, c]
            a.imshow(body_crop(imgs[k]), cmap="gray", vmin=0, vmax=255)
            a.set_xticks([]); a.set_yticks([]); a.grid(False)
            for sp in a.spines.values():
                sp.set_visible(False)
            a.text(0.03, 0.97, SITE_LONG.get(info.Hospital[k], info.Hospital[k]), transform=a.transAxes,
                   color="white", fontsize=7, va="top")
        ax[r, 0].set_ylabel(CLASS_N[yv], fontsize=7.5)
    cap = ("Representative axial non-contrast CT slices from the three sites. Top row, stone; bottom row, "
           "non-stone; one slice per patient, shown at the released grey scale without windowing and "
           "cropped to the body outline for display. "
           "Images: Abdalla et al. (2025), CC BY 4.0.")
    return fig, cap


def fig_duplicates(S, ham_max=6, ssim_min=0.95):
    pr = need(S.csv("duplicate_candidate_pairs.csv", "meta"), "Metadata/duplicate_candidate_pairs.csv")
    t3c = S.table("3c")
    thumbs = S.npy("dup_pairs_img.npy")
    tinfo = S.csv("dup_pairs.csv", "fd")
    has_t = thumbs is not None and tinfo is not None and len(tinfo)
    if has_t:
        nt = min(len(tinfo), 6)
        fig = plt.figure(figsize=(DOUBLE, 4.75))
        g0 = fig.add_gridspec(2, 1, height_ratios=[2.55, 1.45], hspace=0.06)
        gt = g0[0].subgridspec(2, nt, wspace=0.04, hspace=0.04)
        gb = g0[1].subgridspec(1, 2, wspace=0.28)
        for k in range(nt):
            pair = body_crop(thumbs[k])
            for r in (0, 1):
                a = fig.add_subplot(gt[r, k])
                a.imshow(pair[r], cmap="gray", vmin=0, vmax=255)
                a.set_xticks([]); a.set_yticks([]); a.grid(False)
                for sp in a.spines.values():
                    sp.set_visible(False)
                q = tinfo.iloc[k]
                pid, lab = (q.Patient_A, q.Label_A) if r == 0 else (q.Patient_B, q.Label_B)
                a.set_title(f"{pid} ({'S' if str(lab).startswith('S') else 'NS'})", fontsize=7, loc="center", pad=1.5)
                if r == 1:
                    tag = "MD5" if bool(q.md5_equal) else f"d={int(q.ham)}, SSIM {q.ssim:.2f}"
                    if str(q.Label_A) != str(q.Label_B):
                        tag += "\nlabel conflict"
                    a.set_xlabel(tag, fontsize=7, color=C["stone"] if "conflict" in tag else C["ink"])
            if k == 0:
                letters(fig.axes[0], 0, x=-0.05, y=1.12)
        axh = fig.add_subplot(gb[0, 0])
        axs = fig.add_subplot(gb[0, 1])
        start = 1
    else:
        fig, (axh, axs) = plt.subplots(1, 2, figsize=(DOUBLE, 2.3))
        start = 0
    cross = pr[pr.cross_patient]
    within = pr[~pr.cross_patient]
    hb = np.arange(-0.5, pr.ham.max() + 1.5, 1)
    axh.hist([within.ham, cross.ham], bins=hb, color=[C["light"], C["baseline"]],
             label=[f"same patient (n = {len(within):,})", f"different patients (n = {len(cross):,})"],
             edgecolor="white", linewidth=0.3, stacked=False)
    axh.set_yscale("log")
    axh.axvline(ham_max + 0.5, color=C["neutral"], lw=0.7, ls=(0, (3, 2)))
    lo_, hi_ = axh.get_ylim()
    axh.set_ylim(lo_, hi_ * 12)
    axh.text(ham_max + 0.3, hi_ * 0.9, f"candidate\nthreshold ({ham_max})", fontsize=7,
             color=C["neutral"], va="top", ha="right")
    axh.set_xlabel("pHash Hamming distance (bits of 64)")
    axh.set_ylabel("Image pairs (log scale)")
    axh.legend(loc="upper left", fontsize=7, frameon=True, facecolor="white", edgecolor="none", framealpha=1)
    cs = cross.dropna(subset=["ssim"])
    conf = (cs.ham <= ham_max) & (cs.ssim >= ssim_min)
    rng = np.random.default_rng(0)
    jit = rng.uniform(-0.25, 0.25, len(cs))
    axs.scatter(cs.ham[~conf] + jit[~conf.values], cs.ssim[~conf], s=3, color=C["light"], lw=0,
                label="not confirmed", rasterized=True)
    axs.scatter(cs.ham[conf & ~cs.md5_equal] + jit[(conf & ~cs.md5_equal).values], cs.ssim[conf & ~cs.md5_equal],
                s=5, color=C["baseline"], lw=0, label="near duplicate", rasterized=True)
    axs.scatter(cs.ham[cs.md5_equal] + jit[cs.md5_equal.values], cs.ssim[cs.md5_equal], s=6, marker="s",
                color=C["stone"], lw=0, label="byte-identical (MD5)", rasterized=True)
    axs.axhline(ssim_min, color=C["neutral"], lw=0.7, ls=(0, (3, 2)))
    axs.axvline(ham_max + 0.5, color=C["neutral"], lw=0.7, ls=(0, (3, 2)))
    axs.set_xlabel("pHash Hamming distance")
    axs.set_ylabel("SSIM (blurred, 256 px)")
    axs.legend(loc="lower left", fontsize=7, markerscale=1.5)
    axs.grid(axis="both")
    letters([axh, axs], start=start)
    kv = dict(zip(t3c.Quantity, t3c.Value)) if t3c is not None else {}
    cap = ("Cross-patient duplicate audit of the training cohort. "
           + ("(a) Examples of images shared by two patient IDs; top and bottom image of each column come "
              "from different patients (S, stone; NS, non-stone). " if has_t else "")
           + f"({'b' if has_t else 'a'}) Hamming distance between perceptual hashes for every candidate pair, "
           f"within and across patients (log scale). ({'c' if has_t else 'b'}) Confirmation by SSIM for "
           f"cross-patient pairs; pairs at or below {ham_max} bits with SSIM >= {ssim_min} count as duplicates. "
           + (f"The audit found {kv.get('Cross-patient exact (MD5) pairs', '?')} byte-identical and "
              f"{kv.get('Cross-patient near-duplicate pairs (pHash+SSIM, not MD5)', '?')} near-duplicate "
              f"cross-patient pairs, linking {kv.get('Patients in a multi-patient cluster', '?')} patients "
              f"into {kv.get('Multi-patient clusters', '?')} clusters." if kv else ""))
    return fig, cap


def fig_annotation(S):
    ir = need(S.csv("kspaf_v23_inter_rater_localisation.csv"), "inter-rater csv")
    bl = S.csv("kspaf_v23_blind_test_scored.csv")
    fig, ax = plt.subplots(1, 3, figsize=(DOUBLE, 2.1), gridspec_kw={"width_ratios": [1, 1, 0.8]})
    ax[0].hist(ir.dist_px, bins=np.arange(0, ir.dist_px.max() + 0.5, 0.5), color=C["baseline"],
               edgecolor="white", linewidth=0.4)
    med = ir.dist_px.median()
    ax[0].axvline(med, color=C["stone"], lw=0.9, ls=(0, (3, 2)))
    ax[0].text(0.98, 0.95, f"median {med:.1f} px", transform=ax[0].transAxes, ha="right", va="top",
               fontsize=7, color=C["stone"])
    ax[0].set_xlabel("Box-centre distance between raters (px)")
    ax[0].set_ylabel("Box pairs")
    ax[1].scatter(ir.dist_px, ir.iou, s=10, color=C["baseline"], edgecolor="white", lw=0.3, zorder=3)
    ax[1].axhline(ir.iou.median(), color=C["neutral"], lw=0.7, ls=(0, (3, 2)))
    ax[1].text(ax[1].get_xlim()[1], ir.iou.median() + 0.02, f"median IoU {ir.iou.median():.2f}",
               ha="right", fontsize=7, color=C["neutral"])
    ax[1].set_xlabel("Box-centre distance (px)")
    ax[1].set_ylabel("Intersection over union")
    ax[1].set_ylim(0, 1.02)
    cap_c = ""
    if bl is not None:
        tp = int(((bl.truth_pos == 1) & (bl.pred_pos == 1)).sum()); P = int((bl.truth_pos == 1).sum())
        tn = int(((bl.truth_pos == 0) & (bl.pred_pos == 0)).sum()); N = int((bl.truth_pos == 0).sum())
        for i, (k, n, lab) in enumerate([(tp, P, "Sensitivity"), (tn, N, "Specificity")]):
            lo, hi = wilson(k, n)
            ax[2].plot([i, i], [lo, hi], color=C["baseline"], lw=1.4, solid_capstyle="butt")
            ax[2].plot(i, k / n, "o", color=C["baseline"], ms=4.5, mec="white", mew=0.6)
            ax[2].text(i + 0.12, k / n, f"{k}/{n}", va="center", fontsize=7)
        ax[2].set_xticks([0, 1], ["Sensitivity", "Specificity"])
        ax[2].set_xlim(-0.5, 1.7)
        ax[2].set_ylim(0.5, 1.02)
        ax[2].set_ylabel("Proportion (95% Wilson CI)")
        cap_c = (f" (c) Detection on the blinded control set ({P} stone, {N} non-stone images) with "
                 f"Wilson intervals.")
    else:
        ax[2].axis("off")
    letters(ax)
    cap = (f"Annotation reliability. (a) Distance between box centres of the two raters ({len(ir)} matched "
           f"boxes). (b) IoU against centre distance: for stones of about 18 px, IoU drops steeply even "
           f"when the raters agree to within two pixels, so centre distance is the more informative "
           f"agreement measure.{cap_c}")
    return fig, cap


def fig_fusion(S):
    t9 = need(S.table("9"), "Table 9")
    oof = need(S.csv("oof_patients_kspaf.csv"), "oof_patients_kspaf.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(DOUBLE, 2.35), gridspec_kw={"width_ratios": [1.15, 1]})
    t9 = t9.copy()
    t9[["lo", "hi"]] = t9.Macro_F1_CI.apply(lambda s: pd.Series(parse_ci(s)))
    fam = {"Length-normalised": C["baseline"], "Extremum-based": C["accent3"], "Selected on validation": C["neutral"]}
    y = np.arange(len(t9))[::-1]
    for yi, (_, r) in zip(y, t9.iterrows()):
        col = C["proposed"] if str(r.Rule).startswith("mean") else fam.get(r.Family, C["neutral"])
        a.plot([r.lo, r.hi], [yi, yi], color=col, lw=1.4, solid_capstyle="butt")
        a.plot(r.Macro_F1, yi, "o", color=col, ms=4, mec="white", mew=0.6, zorder=3)
        a.text(1.004, yi, f"{int(r.Errors)}", va="center", fontsize=7)
    a.text(1.004, y[0] + 0.9, "errors", fontsize=7, color=C["neutral"])
    a.set_yticks(y, [str(r).replace("_", " ").replace("valselected", "selected on val.") for r in t9.Rule])
    a.set_xlim(min(0.86, t9.lo.min() - 0.01), 1.014)
    a.set_ylim(y[-1] - 0.7, y[0] + 1.3)
    a.set_xlabel("Patient macro-F1 (95% patient-level CI)")
    xgrid(a)
    a.legend(handles=[Line2D([], [], color=C["proposed"], marker="o", lw=1.2, ms=3.5, label="primary rule (mean)")]
             + [Line2D([], [], color=v, marker="o", lw=1.2, ms=3.5, label=k.lower()) for k, v in fam.items()],
             loc="upper left", fontsize=7)
    s0 = oof[oof.seed == oof.seed.min()]
    q = s0[s0.y == 0]
    b.scatter(q.n_slices, q["noisy_or"], s=9, marker="o", color=C["accent3"], edgecolor="white", lw=0.3,
              label="noisy-OR rule")
    b.scatter(q.n_slices, q["mean"], s=9, marker="s", color=C["baseline"], edgecolor="white", lw=0.3,
              label="mean rule")
    nn = np.arange(1, q.n_slices.max() + 2)
    for p_, xl in ((0.05, 24), (0.1, 12)):
        b.plot(nn, 1 - (1 - p_) ** nn, color=C["neutral"], lw=0.6, ls=(0, (2, 2)))
        b.text(xl + 1, 1 - (1 - p_) ** xl - 0.02, f"p = {p_}", fontsize=7, color=C["neutral"], va="top")
    b.axhline(0.5, color=C["light"], lw=0.6)
    b.set_xlabel("Slices per patient")
    b.set_ylabel("Patient score")
    b.set_title(f"Non-stone patients (n = {len(q)})", fontsize=7)
    b.set_ylim(-0.03, 1.03)
    b.legend(loc="center right", bbox_to_anchor=(1.0, 0.42), fontsize=7)
    letters([a, b])
    m = t9[t9.Rule.str.startswith("mean")].iloc[0]
    cap = (f"Slice-to-patient fusion on pooled out-of-fold predictions. (a) Patient macro-F1 of each rule, "
           f"mean of three seeds, with 95% patient-level cluster bootstrap intervals (seed {int(oof.seed.min())}) "
           f"and misclassified patients. The pre-specified mean rule reaches {m.Macro_F1:.3f} "
           f"({int(m.Errors)} error). (b) Patient score of non-stone patients against their number of slices. "
           f"Noisy-OR scores rise with slice count as predicted for independent slice false-positive "
           f"probabilities p of 5-10% (dashed), whereas mean-rule scores stay low.")
    return fig, cap


def fig_calibration(S, n_bins=10):
    oof = need(S.csv("oof_patients_kspaf.csv"), "oof_patients_kspaf.csv")
    t11 = S.table("11")
    s0 = oof[oof.seed == oof.seed.min()]
    y, p = s0.y.values, s0["mean"].values
    fig, (a, b) = plt.subplots(1, 2, figsize=(ONEHALF, 2.4))
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    xs, ys, ns = [], [], []
    for k in range(n_bins):
        m = idx == k
        if m.any():
            xs.append(p[m].mean()); ys.append(y[m].mean()); ns.append(m.sum())
    ece = sum(n * abs(xx - yy) for xx, yy, n in zip(xs, ys, ns)) / len(p)
    a.plot([0, 1], [0, 1], color=C["light"], lw=0.7, ls=(0, (3, 2)))
    a.plot(xs, ys, color=C["proposed"], lw=0.9)
    a.scatter(xs, ys, s=np.array(ns) * 1.2 + 6, color=C["proposed"], edgecolor="white", lw=0.5, zorder=3)
    for xx, yy, n in zip(xs, ys, ns):
        if n <= 5:
            a.text(xx, yy + 0.06 if yy < 0.5 else yy - 0.07, str(n), fontsize=7, ha="center",
                   va="center", color=C["neutral"])
    a.set_xlim(-0.02, 1.02); a.set_ylim(-0.02, 1.05)
    a.set_aspect("equal")
    a.grid(axis="both")
    a.set_xlabel("Predicted probability (mean rule)")
    a.set_ylabel("Observed stone frequency")
    a.text(0.03, 0.97, f"ECE {ece:.3f}", transform=a.transAxes, va="top", fontsize=7)
    th = np.linspace(0.01, 0.6, 120)
    prev = y.mean()
    nb = [((p >= t) & (y == 1)).mean() - ((p >= t) & (y == 0)).mean() * t / (1 - t) for t in th]
    b.plot(th, nb, color=C["proposed"], label="KS-PAF-Net")
    b.plot(th, prev - (1 - prev) * th / (1 - th), color=C["neutral"], ls=(0, (3, 2)), lw=0.9, label="treat all")
    b.axhline(0, color=C["ink"], lw=0.6, label="treat none")
    b.set_ylim(-0.05, prev + 0.05)
    b.set_xlabel("Threshold probability")
    b.set_ylabel("Net benefit")
    b.legend(loc="lower left")
    letters([a, b])
    note = ""
    if t11 is not None:
        pt = t11[t11.Level == "Patient"]
        note = (f" Temperature scaling was not identifiable at patient level ({pt.Folds_T_not_identifiable.iat[0]} "
                f"folds, validation scores perfectly separated), so raw and calibrated scores coincide; "
                f"ECE over seeds {pt.ECE_before.astype(float).min():.3f}-{pt.ECE_before.astype(float).max():.3f}.")
    cap = (f"Calibration and clinical utility, pooled out-of-fold patients (seed {int(oof.seed.min())}, "
           f"n = {len(s0)}). (a) Reliability diagram, {n_bins} equal-width bins; marker area is proportional to "
           f"the number of patients in the bin (small bins labelled).{note} (b) Decision curve.")
    return fig, cap


XAI_METHODS = [("Grad-CAM++ deep, aligned (v2.3)", "Grad-CAM++, deep, aligned", C["proposed"], "o", "-"),
               ("Grad-CAM++ deep, bilinear (v2.2)", "Grad-CAM++, deep, bilinear", C["accent2"], "D", (0, (4, 1.5))),
               ("Grad-CAM++ shallow, aligned (v2.3)", "Grad-CAM++, shallow", C["baseline"], "s", "-"),
               ("Random baseline", "Random point", C["neutral"], "^", "-")]


def fig_xai(S):
    x = need(S.csv("xai_per_image.csv"), "xai_per_image.csv").copy()
    x["Patient"] = x.Filename.str.split("_").str[0]
    tols = sorted(int(c.split("_")[1]) for c in x.columns if c.startswith("hit_"))
    fig, (a, b) = plt.subplots(1, 2, figsize=(DOUBLE, 2.6), gridspec_kw={"width_ratios": [1.1, 1]})
    ends = []
    for key, lab, col, mk, ls in XAI_METHODS:
        g = x[x.Method == key]
        if not len(g):
            continue
        res = [cluster_boot(g[f"hit_{t}"], g.Patient) for t in tols]
        m, lo, hi = map(np.array, zip(*res))
        if "bilinear" not in key:
            a.fill_between(tols, lo, hi, color=col, alpha=0.13, lw=0)
        a.plot(tols, m, marker=mk, color=col, ls=ls, ms=3.3, mec="white", mew=0.5, label=lab)
        ends.append([m[-1], m[-1], col])
    ends.sort(key=lambda e: e[0])
    for i in range(1, len(ends)):
        if ends[i][1] - ends[i - 1][1] < 0.065:
            ends[i][1] = ends[i - 1][1] + 0.065
    for val, ypos, col in ends:
        a.annotate(f"{val*100:.1f}%", (tols[-1], val), xytext=(tols[-1] + 1.2, ypos), textcoords="data",
                   va="center", fontsize=7, color="black")
    a.set_xticks(tols)
    a.set_xlim(tols[0] - 1, tols[-1] + 7)
    a.set_ylim(-0.02, 1.0)
    a.set_xlabel("Tolerance around annotated box (input px)")
    a.set_ylabel("Pointing-game hit rate")
    a.legend(loc="upper left", fontsize=7)
    for key, lab, col, mk, ls in XAI_METHODS[:3:2]:
        g = x[x.Method == key]
        b.scatter(g.dx, g.dy, s=8, marker=mk, color=col, alpha=0.75, lw=0, label=lab)
    b.axhline(0, color=C["neutral"], lw=0.6); b.axvline(0, color=C["neutral"], lw=0.6)
    lim = np.nanpercentile(np.abs(x[x.Method != "Random baseline"][["dx", "dy"]].values), 99) * 1.05
    b.set_xlim(-lim, lim); b.set_ylim(lim, -lim)
    b.set_aspect("equal", adjustable="datalim")
    b.grid(axis="both")
    b.set_xlabel("Peak minus box centre, x (px)")
    b.set_ylabel("Peak minus box centre, y (px)")
    b.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=7)  # outside: no point hidden
    letters([a, b])
    n_img, n_pt = x[x.Method == XAI_METHODS[0][0]].shape[0], x.Patient.nunique()
    pg = x[x.Method == XAI_METHODS[0][0]][f"hit_{tols[-1]}"].mean()
    rd = x[x.Method == "Random baseline"][f"hit_{tols[-1]}"].mean()
    cap = (f"Localisation of Grad-CAM++ on {n_img} out-of-fold slices with an annotated stone box "
           f"({n_pt} patients, seed 0). (a) Pointing-game hit rate against the tolerance around the box; "
           f"shaded bands are 95% patient-cluster bootstrap intervals. At {tols[-1]} px the aligned deep map "
           f"hits {pg*100:.1f}% against {rd*100:.1f}% for a random point; the shallow map plateaus because "
           f"its peak lies either on the stone or far from it. (b) Offset of the saliency peak from the box "
           f"centre.")
    return fig, cap


def fig_gradcam(S, cmap="inferno"):
    base = need(S.npy("gradcam_base.npy"), "Results/figdata/gradcam_base.npy (v2.3.10)")
    sal = need(S.npy("gradcam_sal.npy"), "gradcam_sal.npy")
    info = need(S.csv("gradcam.csv", "fd"), "gradcam.csv")
    boxes = need(S.csv("gradcam_boxes.csv", "fd"), "gradcam_boxes.csv")
    n = len(info)
    fig = plt.figure(figsize=(DOUBLE, (DOUBLE - 0.5) / n * 2 + 0.35))
    gs = fig.add_gridspec(2, n + 1, width_ratios=[1] * n + [0.04], wspace=0.03, hspace=0.03)
    im = None
    for k in range(n):
        b0 = base[k].astype(float)
        win = crop_window(b0)
        oy, ox = (win[0], win[1]) if win else (0, 0)
        for r in (0, 1):
            a = fig.add_subplot(gs[r, k])
            a.imshow(apply_window(b0, win), cmap="gray", vmin=0, vmax=1)
            if r:
                s = sal[k].astype(float)
                s = apply_window((s - s.min()) / (np.ptp(s) + 1e-9), win)
                im = a.imshow(s, cmap=cmap, alpha=0.5, vmin=0, vmax=1)
            for bx in boxes[boxes.panel == k].itertuples():
                a.add_patch(Rectangle((bx.x0 - ox, bx.y0 - oy), bx.x1 - bx.x0, bx.y1 - bx.y0, fill=False,
                                      ec="#39D353" if r == 0 else "white", lw=0.8))
            a.set_xticks([]); a.set_yticks([]); a.grid(False)
            for sp in a.spines.values():
                sp.set_visible(False)
            if r == 0:
                q = info.iloc[k]
                lab = "hit" if int(q.hit_10) else "miss"
                d = float(np.hypot(q.dx, q.dy))
                a.set_title(f"{lab}, peak {d:.0f} px from box", fontsize=7, loc="center", pad=2)
            if k == 0:
                a.set_ylabel(["CT + annotated box", "Grad-CAM++ (deep)"][r], fontsize=7)
    cax = fig.add_subplot(gs[1, n])
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([0, 1], labels=["low", "high"])
    cb.ax.tick_params(labelsize=6, length=0)
    cb.outline.set_linewidth(0.4)
    cap = (f"Aligned Grad-CAM++ on out-of-fold test slices (model never trained on the patient), cropped to the "
           f"body for display. Top, CT with "
           f"annotated box (green); bottom, saliency overlay (white box). {int(info.hit_10.sum())} hits and "
           f"{int((1 - info.hit_10).sum())} miss at 10 px tolerance; titles give the distance of the saliency "
           f"peak from the box centre.")
    return fig, cap


def fig_attention(S, n_show=6, method="w_gated"):
    a = need(S.csv("attention_profiles_seed0.csv", "fd"), "Results/figdata/attention_profiles_seed0.csv (v2.3.10)")
    t14b = S.table("14b")
    pts = (a[(a.y == 1)].groupby("Patient_ID").agg(n=("boxed", "size"), k=("boxed", "sum"))
           .query("k > 0 and n >= 4").index[:n_show])
    nc = 3
    nr = int(np.ceil(len(pts) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(DOUBLE, 1.45 * nr + 0.2), squeeze=False)
    for ax, pid in zip(axs.flat, pts):
        g = a[a.Patient_ID == pid].sort_values("slice_idx")
        w = g[method].values / g[method].sum()
        pr = g.prob.values / g.prob.sum()
        xs = np.arange(len(g))
        ax.bar(xs, w, color=np.where(g.boxed.values == 1, C["stone"], C["light"]), width=0.8)
        ax.plot(xs, pr, color=C["ink"], lw=0.7, marker=".", ms=2.5)
        ax.axhline(1 / len(g), color=C["neutral"], lw=0.6, ls=(0, (2, 2)))
        ax.set_title(f"{pid}, {len(g)} slices, {int(g.boxed.sum())} boxed", fontsize=7)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
        ax.tick_params(labelsize=6)
    for ax in list(axs.flat)[len(pts):]:
        ax.axis("off")
    for ax in axs[:, 0]:
        ax.set_ylabel("Weight", fontsize=7)
    for ax in axs[-1, :]:
        ax.set_xlabel("Slice (ordered)", fontsize=7)
    fig.legend(handles=[Patch(color=C["stone"], label="slice with annotated box"),
                        Patch(color=C["light"], label="other slice"),
                        Line2D([], [], color=C["ink"], marker=".", lw=0.7, label="encoder probability (normalised)"),
                        Line2D([], [], color=C["neutral"], ls=(0, (2, 2)), lw=0.6, label="uniform weight")],
               loc="outside lower center", ncol=4, fontsize=7)
    note = ""
    if t14b is not None:
        r = t14b.set_index("Method")
        if "Gated ABMIL" in r.index:
            q = r.loc["Gated ABMIL"]
            note = (f" Over {int(q.Patients)} patients, the rank-AUC of attention for boxed slices was "
                    f"{q.Rank_AUC:.2f} {q.Rank_AUC_CI} (chance 0.5).")
    cap = ("Gated-ABMIL attention over the slices of out-of-fold stone patients (seed 0). Bars: attention "
           "weight; line: encoder slice probability normalised over the bag." + note +
           " Unboxed slices may still contain a stone, so agreement is a lower bound.")
    return fig, cap


def fig_baselines(S):
    t17c = need(S.table("17c"), "Table 17c")
    t17 = need(S.table("17"), "Table 17")
    ms = S.csv("multiseed_per_seed.csv")
    params = dict(zip(t17.Arm, t17.Params))
    d = t17c.copy()
    d["Params"] = d.Arm.map(params)
    arms = d[d.Family != "Reference"].copy()
    arms[["lo", "hi"]] = arms.dMacro_F1_mean_CI.apply(lambda s: pd.Series(parse_ci(s)))
    order = list(arms[arms.Family == "Baseline"].sort_values("Params").Arm) + list(arms[arms.Family == "Ablation"].Arm)
    arms = arms.set_index("Arm").loc[order].reset_index()
    short = lambda s: s.replace(" (lr 3e-5)", "").replace(" (lr 1e-4)", "")
    fig, (a, b) = plt.subplots(1, 2, figsize=(DOUBLE, 2.6), gridspec_kw={"width_ratios": [1.15, 1]})
    y = np.arange(len(arms))[::-1]
    xr = max(0.045, arms.hi.max() + 0.025)
    for yi, (_, r) in zip(y, arms.iterrows()):
        col = C["baseline"] if r.Family == "Baseline" else C["ablation"]
        a.plot([r.lo, r.hi], [yi, yi], color=col, lw=1.4, solid_capstyle="butt")
        a.plot(r.dMacro_F1_mean, yi, "o", color=col, ms=4, mec="white", mew=0.6, zorder=3)
        a.text(xr - 0.012, yi, r.Errors_per_seed, va="center", ha="left", fontsize=7)
    a.text(xr - 0.012, y[0] + 0.9, "errors/seed", fontsize=7, ha="left", color=C["neutral"])
    a.axvline(0, color=C["neutral"], lw=0.6, ls=(0, (3, 2)))
    a.set_yticks(y, [short(s) for s in arms.Arm])
    a.set_xlim(min(-0.11, arms.lo.min() - 0.01), xr + 0.022)
    a.set_ylim(y[-1] - 1.1, y[0] + 1.3)
    a.text(a.get_xlim()[0] + 0.004, y[-1] - 0.8, "worse than KS-PAF-Net", fontsize=7, color=C["neutral"])
    a.text(0.002, y[-1] - 0.8, "better", fontsize=7, color=C["neutral"])
    a.set_xlabel("$\\Delta$ patient macro-F1 vs KS-PAF-Net (3 seeds, 95% CI)")
    xgrid(a)
    bas = d[d.Family.isin(["Baseline", "Reference"])]
    pos = {"KS-PAF-Net": (1.0, -0.0016, "center"), "EfficientNet-B0": (1.0, -0.0015, "center"),
           "DenseNet-121": (0.87, 0, "right"), "ViT-S/16": (0.88, 0, "right"), "ResNet-50": (0.88, 0, "right"),
           "Swin-T": (1.13, 0, "left"), "ConvNeXt-T": (1.13, 0, "left")}
    for _, r in bas.iterrows():
        ref = r.Family == "Reference"
        col = C["proposed"] if ref else C["baseline"]
        xx = r.Params / 1e6
        if ms is not None:
            sv = ms[ms.Arm == r.Arm].Patient_Macro_F1.values
            b.scatter(np.full(len(sv), xx), sv, s=9, color=col, alpha=0.35, lw=0, zorder=2)
        b.plot(xx, r.Patient_Macro_F1_mean, "D" if ref else "o", color=col, ms=5 if ref else 4, mec="white", mew=0.6, zorder=3)
        nm = "KS-PAF-Net" if ref else short(r.Arm)
        mx, dy, ha = pos.get(nm, (1.13, 0, "left"))
        b.text(xx * mx, r.Patient_Macro_F1_mean + dy, nm, fontsize=7, ha=ha, va="center",
               fontweight="bold" if ref else "normal")
    b.set_xscale("log")
    b.set_xticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"])
    b.xaxis.set_minor_formatter(plt.NullFormatter())
    b.set_xlim(0.9, 90)
    msb = ms[ms.Arm.isin(bas.Arm)] if ms is not None else None
    lo_y = min(0.975, (msb.Patient_Macro_F1.min() if msb is not None and len(msb) else 0.98) - 0.003)
    b.set_ylim(lo_y, 1.004)
    b.set_xlabel("Trainable parameters (millions, log scale)")
    b.set_ylabel("Patient macro-F1")
    b.text(0.98, 0.04, "large marker: mean of 3 seeds\nfaint dots: single seeds", transform=b.transAxes,
           ha="right", va="bottom", fontsize=7, color=C["neutral"])
    letters([a, b])
    ref = d[d.Family == "Reference"].iloc[0]
    ab = arms[arms.Family == "Ablation"]
    cap = (f"KS-PAF-Net against six pretrained encoders and three ablations, three seeds each, identical "
           f"cluster-disjoint folds. (a) Difference in patient macro-F1 from KS-PAF-Net (positive: arm better), "
           f"mean over seeds with pooled 95% patient-level bootstrap intervals; numbers are misclassified "
           f"patients per seed (KS-PAF-Net {ref.Errors_per_seed}). (b) Patient macro-F1 against trainable "
           f"parameters. All encoders lie within about one patient per seed of KS-PAF-Net "
           f"({ref.Params/1e6:.2f} M parameters); no pairwise difference survived Holm correction in any seed. "
           f"Ablations cost {abs(ab.dMacro_F1_mean.max())*100:.0f}-{abs(ab.dMacro_F1_mean.min())*100:.0f} points.")
    return fig, cap


def _slice_budget(sl, ks=(1, 2, 3, 5, 10), reps=200, seed=0):
    rng = np.random.default_rng(seed)
    t = sl[sl.split == "test"]
    out = []
    for sd, g in t.groupby("seed"):
        grp = [(gg.prob.values, int(gg.Target.iat[0])) for _, gg in g.groupby("Patient_ID")]
        yy = np.array([y for _, y in grp])
        for k in list(ks) + ["all"]:
            for r in range(1 if k == "all" else reps):
                sc = np.array([pr.mean() if k == "all" else rng.choice(pr, min(k, len(pr)), replace=False).mean()
                               for pr, _ in grp])
                out.append(dict(seed=sd, k=k, rep=r, AUC=_auc(yy, sc),
                                F1=_macro_f1(yy, (sc >= 0.5).astype(int)),
                                err=int(((sc >= 0.5) != yy).sum())))
    return pd.DataFrame(out)


def fig_loho_budget(S):
    t16 = need(S.table("16"), "Table 16")
    sl = S.csv("oof_slices_kspaf.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(DOUBLE, 2.3), gridspec_kw={"width_ratios": [1, 1.1]})
    t = t16.copy()
    t[["lo", "hi"]] = t.Macro_F1_CI.apply(lambda s: pd.Series(parse_ci(s)))
    y = np.arange(len(t))[::-1]
    for yi, (_, r) in zip(y, t.iterrows()):
        a.plot([r.lo, r.hi], [yi, yi], color=C["baseline"], lw=1.4, solid_capstyle="butt")
        a.plot(r.Patient_Macro_F1, yi, "o", color=C["baseline"], ms=4, mec="white", mew=0.6, zorder=3)
        a.text(1.006, yi, f"{r.Patients} pts, {r.Errors} err", va="center", fontsize=7)
    a.set_yticks(y, [s.replace(" Medical City", "").replace(" Hospital", "") for s in t.Held_out])
    a.set_xlim(min(0.87, t.lo.min() - 0.01), 1.07)
    a.set_xticks([v for v in (0.88, 0.92, 0.96, 1.00) if v >= a.get_xlim()[0]])
    a.set_ylim(y[-1] - 0.7, y[0] + 0.7)
    a.set_xlabel("Patient macro-F1, held-out hospital (95% CI)")
    xgrid(a)
    cap_b = ""
    if sl is not None:
        bd = _slice_budget(sl)
        S.save_table(bd.groupby("k", sort=False).agg(
            AUC=("AUC", "mean"), AUC_p2_5=("AUC", lambda v: v.quantile(0.025)), AUC_p97_5=("AUC", lambda v: v.quantile(0.975)),
            Macro_F1=("F1", "mean"), Errors_mean=("err", "mean")).round(4).reset_index()
            .rename(columns={"k": "Slices_per_patient"}), "TableS_slice_budget.csv")
        ks = [k for k in bd.k.unique() if k != "all"]
        xs = list(range(len(ks) + 1))
        lab = [str(k) for k in ks] + ["all"]
        for met, col, mk in [("AUC", C["baseline"], "o"), ("F1", C["proposed"], "s")]:
            q = bd.groupby("k", sort=False)[met]
            m = [q.get_group(k).mean() for k in ks + ["all"]]
            lo = [q.get_group(k).quantile(0.025) for k in ks + ["all"]]
            hi = [q.get_group(k).quantile(0.975) for k in ks + ["all"]]
            b.fill_between(xs, lo, hi, color=col, alpha=0.15, lw=0)
            b.plot(xs, m, marker=mk, color=col, ms=3.3, mec="white", mew=0.5,
                   label="patient AUC" if met == "AUC" else "patient macro-F1")
        b.set_xticks(xs, lab)
        b.set_xlabel("Slices drawn per patient (mean rule)")
        b.set_ylabel("Score")
        b.legend(loc="lower right")
        k1 = bd[bd.k == 1]
        cap_b = (f" (b) Slice budget: patient AUC and macro-F1 when only k randomly drawn test slices per "
                 f"patient are averaged (200 draws x 3 seeds; band: 2.5-97.5 percentile of draws). One slice "
                 f"per patient already gives AUC {k1.AUC.mean():.3f} and macro-F1 {k1.F1.mean():.3f}, so the "
                 f"internal task is close to saturated at slice level.")
    else:
        b.axis("off")
    letters([a, b])
    cap = ("Generalisation across sites and slice budget. (a) Leave-one-hospital-out: patient macro-F1 on "
           "each held-out site with 95% patient bootstrap intervals." + cap_b)
    return fig, cap


def fig_external(S):
    sl = need(S.csv("external_islam_slices.csv"), "Results/external_islam_slices.csv (v2.3.9+)")
    aq = need(S.csv("external_islam_acquisitions.csv"), "external_islam_acquisitions.csv")
    summ = S.json("external_summary.json") or {}
    yv = (sl.Class.astype(str).str.lower() == "stone").astype(int).values
    if "Label_conflict" in sl:
        keep = ~sl.Label_conflict.astype(bool).values
    else:
        keep = np.ones(len(sl), bool)
    fig, ax = plt.subplots(1, 3, figsize=(DOUBLE, 2.45), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    seeds = [c for c in sl.columns if c.startswith("prob_seed")]
    for c in seeds:
        f, t = _roc(yv[keep], sl[c].values[keep])
        ax[0].plot(f, t, color=C["baseline"], lw=0.7, alpha=0.45)
    f, t = _roc(yv[keep], sl.prob_ensemble.values[keep])
    auc_e = _auc(yv[keep], sl.prob_ensemble.values[keep])
    ax[0].plot(f, t, color=C["proposed"], lw=1.3, label=f"ensemble (AUC {auc_e:.3f})")
    ax[0].plot([], [], color=C["baseline"], lw=0.7, alpha=0.45, label="single seeds")
    ax[0].plot([0, 1], [0, 1], color=C["light"], lw=0.7, ls=(0, (3, 2)))
    ax[0].set_xlabel("1 $-$ specificity"); ax[0].set_ylabel("Sensitivity")
    ax[0].set_title(f"Slices (n = {keep.sum():,})", fontsize=7)
    ax[0].legend(loc="lower right"); ax[0].set_aspect("equal"); ax[0].grid(axis="both")
    ya = aq.Stone.astype(int).values
    n_sat = int((aq["noisy_or"] >= 1 - 1e-6).sum()) if "noisy_or" in aq else 0
    for r, col, ls in [("mean", C["proposed"], "-"), ("median", C["accent2"], (0, (4, 1.5))),
                       ("max", C["baseline"], "-"), ("top3", C["accent3"], (0, (1, 1)))]:
        if r in aq:
            f, t = _roc(ya, aq[r])
            ax[1].plot(f, t, color=col, ls=ls, lw=1.0, label=f"{r.replace('_', '-')} ({_auc(ya, aq[r]):.3f})",
                       drawstyle="steps-post")
    ax[1].plot([0, 1], [0, 1], color=C["light"], lw=0.7, ls=(0, (3, 2)))
    ax[1].set_xlabel("1 $-$ specificity"); ax[1].set_ylabel("Sensitivity")
    ax[1].set_title(f"Acquisitions ({ya.sum()} stone / {(1 - ya).sum()} normal)", fontsize=7)
    ax[1].legend(loc="lower right", fontsize=7); ax[1].set_aspect("equal"); ax[1].grid(axis="both")
    for yy in (0, 1):
        q = aq[ya == yy]
        ax[2].scatter(q.n_slices, q["mean"], s=10, facecolor=CLASS_C[yy] if yy else "white",
                      edgecolor=CLASS_C[yy], lw=0.6, label="stone" if yy else "normal")
    thr = summ.get("threshold_mean_ensemble")
    if thr is not None:
        ax[2].axhline(thr, color=C["neutral"], lw=0.7, ls=(0, (3, 2)), label="validation threshold")
    ax[2].set_xscale("log")
    ax[2].set_xlabel("Slices in acquisition (log scale)")
    ax[2].set_ylabel("Acquisition score (mean rule)")
    ax[2].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=7,
                 handlelength=1.2, columnspacing=0.8)  # above the axes: no point hidden
    letters(ax)
    cap = (f"Zero-shot external test on the axial subset of Islam et al. (2022), with acquisitions recovered by "
           f"the scan-run rule of Uçar (2026). (a) Slice ROC for each seed's five-fold ensemble (faint) and the "
           f"three-seed ensemble (AUC {auc_e:.3f}). (b) Acquisition-level ROC for four fusion rules. Noisy-OR is not "
           f"drawn: it lies within 10^-6 of 1 for {n_sat} of {len(aq)} acquisitions, so its AUC is decided "
           f"by ties (Table 21). (c) Mean-rule score against acquisition size (log scale) for each stone and "
           f"normal acquisition, with the validation threshold: stone acquisitions are short and normal ones long, "
           f"so count-sensitive rules can separate classes by size alone.")
    return fig, cap


def fig_external_duplicates(S):
    th = need(S.npy("ext_dup_pairs_img.npy"), "Results/figdata/ext_dup_pairs_img.npy (v2.3.10)")
    info = need(S.csv("ext_dup_pairs.csv", "fd"), "ext_dup_pairs.csv")
    n = min(len(info), 8)
    fig, ax = plt.subplots(2, n, figsize=(DOUBLE, DOUBLE / n * 2 + 0.75), squeeze=False,
                           gridspec_kw=dict(wspace=0.03, hspace=0.03))
    for k in range(n):
        q = info.iloc[k]
        pair = body_crop(th[k])
        for r in (0, 1):
            a = ax[r, k]
            a.imshow(pair[r], cmap="gray", vmin=0, vmax=255)
            a.set_xticks([]); a.set_yticks([]); a.grid(False)
            for sp in a.spines.values():
                sp.set_visible(False)
            acq, cls = (q.Acq_A, q.Class_A) if r == 0 else (q.Acq_B, q.Class_B)
            a.set_title(f"{acq}\n{cls}", fontsize=7, loc="center", pad=1.5)
        tag = "MD5" if bool(q.md5_equal) else f"d={int(q.ham)}, SSIM {q.ssim:.2f}"
        conflict = bool(q.cross_class)
        ax[1, k].set_xlabel(tag + ("\nclass conflict" if conflict else ""), fontsize=7,
                            color=C["stone"] if conflict else C["ink"])
    cap = ("External set: the same image content stored in two different scan-run acquisitions, found by the "
           "all-pairs audit but invisible to the adjacent-file grouping rule. Column titles give acquisition "
           "and class folder; pairs across class folders are label conflicts and were excluded.")
    return fig, cap


def fig_patient_roc(S):
    oof = need(S.csv("oof_patients_kspaf.csv"), "oof_patients_kspaf.csv")
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes
    fig, ax = plt.subplots(figsize=(SINGLE, SINGLE * 0.92))
    ins = inset_axes(ax, width="52%", height="52%", loc="lower right", borderpad=1.6)
    for col, lab, cc, ls in [("mean", "mean (primary)", C["proposed"], "-"), ("max", "max", C["baseline"], "-"),
                             ("noisy_or", "noisy-OR", C["accent2"], (0, (4, 1.5)))]:
        aucm = np.mean([_auc(g.y, g[col]) for _, g in oof.groupby("seed")])
        for s, g in oof.groupby("seed"):
            f, t = _roc(g.y, g[col])
            kw = dict(color=cc, ls=ls, lw=1.0, alpha=1 if s == oof.seed.min() else 0.35, drawstyle="steps-post")
            ax.plot(f, t, label=f"{lab} (AUC {aucm:.4f})" if s == oof.seed.min() else None, **kw)
            ins.plot(f, t, **kw)
    ax.plot([0, 1], [0, 1], color=C["light"], lw=0.7, ls=(0, (3, 2)))
    ax.add_patch(Rectangle((0, 0.8), 0.2, 0.205, fill=False, ec=C["neutral"], lw=0.6, ls=(0, (2, 1))))
    ax.set_xlim(-0.01, 1); ax.set_ylim(0, 1.01); ax.set_aspect("equal"); ax.grid(axis="both")
    ax.set_xlabel("1 $-$ specificity"); ax.set_ylabel("Sensitivity")
    ins.set_xlim(0, 0.2); ins.set_ylim(0.8, 1.005); ins.tick_params(labelsize=6); ins.grid(axis="both")
    for sp in ("top", "right"):
        ins.spines[sp].set_visible(True)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.93), fontsize=7)
    cap = (f"Patient-level ROC of three fusion rules, pooled out-of-fold, {oof.Patient_ID.nunique()} patients; "
           f"first seed solid, other seeds faint; legend AUC is the mean over seeds. Inset: dashed region.")
    return fig, cap


# study flow
def _box(ax, x, y, w, h, text, fc="white", ec=None, fs=6.3, bold_first=True):
    from matplotlib.patches import FancyBboxPatch
    ec = ec or C["ink"]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012",
                                fc=fc, ec=ec, lw=0.6, transform=ax.transAxes, clip_on=False))
    lines = text.split("\n")
    if bold_first and len(lines) > 1:
        ax.text(x + w / 2, y + h - 0.018, lines[0], ha="center", va="top", fontsize=fs, fontweight="bold",
                transform=ax.transAxes)
        ax.text(x + w / 2, y + h - 0.018 - 0.040, "\n".join(lines[1:]), ha="center", va="top", fontsize=fs - 0.3,
                transform=ax.transAxes, linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, transform=ax.transAxes,
                linespacing=1.25)


def _arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color=C["ink"], mutation_scale=6, shrinkA=0, shrinkB=0))


def fig_flow(S):
    t1 = S.table("1")
    t3c = need(S.table("3c"), "Table 3c")
    oof = need(S.csv("oof_patients_kspaf.csv"), "oof_patients_kspaf.csv")
    kv = dict(zip(t3c.Quantity, t3c.Value))
    k1 = dict(zip(t1["Integrity check"], t1.Observed)) if t1 is not None else {}
    n_img0 = int(k1.get("Total images", 3364)); n_pt0 = int(k1.get("Total patients", 201))
    p0 = oof[oof.seed == oof.seed.min()]
    n_pt, n_st = len(p0), int(p0.y.sum())
    n_img = int(kv.get("Analysis cohort: images", p0.n_slices.sum()))
    seeds = sorted(oof.seed.unique())
    t9, t17c, t12, t16 = S.table("9"), S.table("17c"), S.table("12"), S.table("16")
    xai_n = None
    if t12 is not None:
        for col in ("N", "n"):
            if col in t12:
                xai_n = int(t12[col].max())
    ext_sl, ext_aq = S.csv("external_islam_slices.csv"), S.csv("external_islam_acquisitions.csv")
    has_ext = ext_sl is not None and ext_aq is not None

    fig = plt.figure(figsize=(DOUBLE, 3.35 if not has_ext else 3.6))
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    L, W = 0.04, 0.54
    # main column
    _box(ax, L, 0.845, W, 0.135, f"Public release (Abdalla et al., 2025)\n{n_pt0} patient IDs, {n_img0:,} axial slices, "
         f"3 sites (Faruq, Mercy, Rania)\nstone / non-stone label per patient folder", fc="#F4F4F4")
    _arrow(ax, L + W / 2, 0.845, L + W / 2, 0.79)
    _box(ax, L, 0.62, W, 0.17, "Duplicate-content audit (all image pairs)\n"
         f"MD5 + pHash (Hamming <= 6) + SSIM (>= 0.95)\n{kv.get('Cross-patient exact (MD5) pairs', '?')} byte-identical and "
         f"{kv.get('Cross-patient near-duplicate pairs (pHash+SSIM, not MD5)', '?')} near-duplicate cross-patient pairs\n"
         f"{kv.get('Multi-patient clusters', '?')} multi-patient clusters ({kv.get('Patients in a multi-patient cluster', '?')} patients)")
    _arrow(ax, L + W / 2, 0.62, L + W / 2, 0.555)
    _box(ax, L, 0.43, W, 0.125, f"Analysis cohort\n{n_pt} patients ({n_st} stone, {n_pt - n_st} non-stone), "
         f"{n_img:,} slices\n{kv.get('Clusters (MD5 + pHash/SSIM)', '?')} duplicate-aware clusters (unit of splitting)",
         fc="#F4F4F4")
    _arrow(ax, L + W / 2, 0.43, L + W / 2, 0.375)
    _box(ax, L, 0.25, W, 0.125, f"5-fold cluster-disjoint cross-validation x {len(seeds)} seeds\n"
         f"each patient tested once per seed; threshold and rule fixed on validation\n"
         f"slice encoder -> patient score (mean rule, pre-specified)")
    # exclusion box
    ex_x = L + W + 0.045
    ax.plot([L + W / 2, ex_x], [0.588, 0.588], color=C["ink"], lw=0.6, transform=ax.transAxes)
    _arrow(ax, ex_x - 0.001, 0.588, ex_x, 0.588)
    _box(ax, ex_x, 0.525, 0.35, 0.125, f"Excluded\n{kv.get('Images excluded for label conflict', '?')} slices in "
         f"label-conflict pairs (same image,\nopposite labels); {n_pt0 - n_pt} patient left without slices",
         fc="white", ec=C["stone"])
    # analyses row
    outs = [("Fusion rules", f"7 rules + validation-\nselected (Table 9)"),
            ("Encoders, ablations", f"{(len(t17c) - 1) if t17c is not None else 9} arms x {len(seeds)} seeds\n(Table 17c)"),
            ("Explainability", f"{xai_n or '?'} OOF slices with\nannotated boxes (Table 12)"),
            ("Site transfer", "leave-one-hospital-\nout (Table 16)")]
    bw, gap = 0.125, 0.013
    x0 = L + W / 2 - (len(outs) * bw + (len(outs) - 1) * gap) / 2
    ax.plot([x0 + bw / 2, x0 + (len(outs) - 1) * (bw + gap) + bw / 2], [0.205, 0.205], color=C["ink"], lw=0.6,
            transform=ax.transAxes)
    ax.plot([L + W / 2, L + W / 2], [0.255, 0.205], color=C["ink"], lw=0.6, transform=ax.transAxes)
    for k, (h, t) in enumerate(outs):
        xx = x0 + k * (bw + gap)
        _arrow(ax, xx + bw / 2, 0.205, xx + bw / 2, 0.17)
        _box(ax, xx, 0.025, bw, 0.145, h + "\n" + t, fs=5.9)
    if has_ext:
        n_s = len(ext_sl); n_conf = int(ext_sl.Label_conflict.sum()) if "Label_conflict" in ext_sl else 0
        n_a = len(ext_aq); a_st = int(ext_aq.Stone.sum())
        _box(ax, ex_x, 0.215, 0.35, 0.235, "External test (zero-shot)\nIslam et al. (2022), axial subset\n"
             f"{n_s:,} slices -> {n_a} scan-run acquisitions\n({a_st} stone, {n_a - a_st} normal; grouping rule of\n"
             f"Uçar, 2026); {n_conf} label-conflict slices excluded\n3-seed fold ensemble, no retraining",
             fc="#F4F4F4", ec=C["baseline"])
        _arrow(ax, L + W, 0.315, ex_x, 0.315)
    cap = (f"Study flow. The public release ({n_pt0} patient IDs, {n_img0:,} slices) was audited for duplicate content "
           f"across patients before any split; slices that appear under both labels were excluded, leaving {n_pt} patients "
           f"and {n_img:,} slices. Duplicate-aware clusters, not patient IDs, define the cross-validation folds."
           + (" The external set was used only for testing." if has_ext else ""))
    return fig, cap


# witness rate
def _bag_rules(x):
    x = np.clip(np.asarray(x, float), 1e-6, 1 - 1e-6)
    xs = np.sort(x)[::-1]
    lg = np.log(x / (1 - x))
    return dict(mean=x.mean(), logit_mean=1 / (1 + np.exp(-lg.mean())), top3=xs[:3].mean(), max=xs[0],
                noisy_or=1 - np.exp(np.log1p(-x).sum()))


def witness_table(sl, Bs=(16, 25, 50, 100, 200), m=3, nrep=3, seed=1):
    rng = np.random.default_rng(seed)
    rules = ["mean", "logit_mean", "top3", "max", "noisy_or"]
    out = []
    for B in (None,) + tuple(Bs):
        per_seed = {r: dict(auc=[], f1=[]) for r in rules}
        for sd, gs in sl.groupby("seed"):
            yt, st, yh = {r: [] for r in rules}, {r: [] for r in rules}, {r: [] for r in rules}
            for f, gf in gs.groupby("fold"):
                bags = {}
                for split in ("val", "test"):
                    g = gf[gf.split == split]
                    rows = []
                    if B is None:
                        for _, q in g.groupby("Patient_ID"):
                            rows.append((int(q.Target.iat[0]), _bag_rules(q.prob.values)))
                    else:
                        neg = g[g.Target == 0].prob.values
                        if len(neg) == 0:
                            continue
                        for _ in range(nrep):
                            for _, q in g[g.Target == 1].groupby("Patient_ID"):
                                w = rng.choice(q.prob.values, size=min(m, len(q)), replace=False)
                                rows.append((1, _bag_rules(np.r_[w, rng.choice(neg, B - len(w))])))
                            for _ in range(g[g.Target == 0].Patient_ID.nunique()):
                                rows.append((0, _bag_rules(rng.choice(neg, B))))
                    bags[split] = rows
                if "val" not in bags or "test" not in bags:
                    continue
                for r in rules:
                    yv = np.array([a for a, _ in bags["val"]]); sv = np.array([b[r] for _, b in bags["val"]])
                    cand = np.unique(sv)
                    best = max(cand, key=lambda t: _macro_f1(yv, sv >= t)) if len(cand) else 0.5
                    ytt = np.array([a for a, _ in bags["test"]]); stt = np.array([b[r] for _, b in bags["test"]])
                    yt[r] += list(ytt); st[r] += list(stt); yh[r] += list(stt >= best)
            for r in rules:
                per_seed[r]["auc"].append(_auc(np.array(yt[r]), np.array(st[r])))
                per_seed[r]["f1"].append(_macro_f1(np.array(yt[r]), np.array(yh[r])))
        for r in rules:
            if B is None:
                per_seed[r]["f1"] = [np.nan, np.nan]
            out.append(dict(Bag="curated (all slices)" if B is None else f"B = {B}, m = {m}",
                            B=np.nan if B is None else B, witness_pct=np.nan if B is None else 100 * m / B, Rule=r,
                            AUC=np.mean(per_seed[r]["auc"]), AUC_SD=np.std(per_seed[r]["auc"], ddof=1),
                            Macro_F1=np.mean(per_seed[r]["f1"]), Macro_F1_SD=np.std(per_seed[r]["f1"], ddof=1)))
    return pd.DataFrame(out)


def _macro_f1(y, yhat):
    y = np.asarray(y).astype(int); yhat = np.asarray(yhat).astype(int)
    f = []
    for c in (0, 1):
        tp = np.sum((y == c) & (yhat == c)); fp = np.sum((y != c) & (yhat == c)); fn = np.sum((y == c) & (yhat != c))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def fig_witness(S):
    sl = need(S.csv("oof_slices_kspaf.csv"), "oof_slices_kspaf.csv")
    sl = sl[sl.arm == "kspaf"] if "arm" in sl else sl
    tab = witness_table(sl)
    S.save_table(tab.round(4), "TableS_witness_rate.csv")
    te = sl[sl.split == "test"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(DOUBLE, 2.35), gridspec_kw={"width_ratios": [1, 1.25]})
    bins = np.linspace(0, 1, 41)
    a.hist(te.prob[te.Target == 0], bins=bins, color=CLASS_C[0], alpha=0.35, histtype="stepfilled", lw=0)
    for yv in (0, 1):
        a.hist(te.prob[te.Target == yv], bins=bins, color=CLASS_C[yv], histtype="step", lw=1.0,
               label=f"{CLASS_N[yv].lower()} slices (n = {(te.Target == yv).sum():,})")
    a.set_yscale("log")
    fpr = [(g.prob[g.Target == 0] >= 0.5).mean() for _, g in te.groupby("seed")]
    fpr9 = [(g.prob[g.Target == 0] >= 0.9).mean() for _, g in te.groupby("seed")]
    a.axvline(0.5, color=C["neutral"], lw=0.6, ls=(0, (3, 2)))
    a.text(0.52, 0.55, f"non-stone slices >= 0.5:\n{min(fpr)*100:.1f}-{max(fpr)*100:.1f}% (per seed)",
           transform=a.transAxes, fontsize=7, color=C["ink"], va="top")
    a.set_xlabel("Out-of-fold slice probability (test slices, 3 seeds)")
    a.set_ylabel("Slices (log scale)")
    a.legend(loc="upper center", fontsize=7)
    order = [("mean", "mean (primary)", C["proposed"], "o", "-"), ("logit_mean", "logit-mean", C["proposed"], "o", (0, (2, 1.5))),
             ("top3", "top-3", C["accent2"], "s", "-"), ("max", "max", C["baseline"], "D", "-"),
             ("noisy_or", "noisy-OR", C["accent3"], "^", "-")]
    sim = tab[tab.B.notna()].sort_values("witness_pct")
    cur = tab[tab.B.isna()].set_index("Rule")
    xcur = sim.witness_pct.max() * 1.9
    for r, lab, col, mk, ls in order:
        q = sim[sim.Rule == r]
        b.plot(q.witness_pct, q.AUC, color=col, ls=ls, marker=mk, ms=3, mec="white", mew=0.4, lw=1.0, label=lab)
        b.plot([xcur], [cur.loc[r, "AUC"]], color=col, marker=mk, ms=3, mec="white", mew=0.4, ls="none")
    b.set_xscale("log")
    xt = sorted(sim.witness_pct.unique())
    b.set_xticks(xt + [xcur], [f"{v:.1f}".rstrip("0").rstrip(".") for v in xt] + ["curated"])
    b.minorticks_off()
    b.axvspan(xt[0] * 0.8, 6.5, color=C["light"], alpha=0.25, lw=0)
    b.text(xt[0] * 0.85, 0.52, "clinical-like\nwitness rate", fontsize=7, color=C["neutral"], va="bottom")
    b.axhline(0.5, color=C["light"], lw=0.6, ls=(0, (3, 2)))
    b.set_ylim(0.45, 1.02)
    b.set_xlabel("Stone slices in the bag (%)  [3 stone slices + filler]")
    b.set_ylabel("Patient AUC (mean of 3 seeds)")
    b.legend(loc="lower right", fontsize=7, ncol=1)
    letters([a, b])
    m = tab.set_index(["Bag", "Rule"])
    worst = sim[sim.witness_pct == sim.witness_pct.min()].set_index("Rule")
    cap = (f"Why fusion rules look equal on this benchmark, and when they would not (simulation). (a) Out-of-fold "
           f"slice probabilities: stone patients' slices are almost all positive (curated bags), while "
           f"{min(fpr)*100:.1f}-{max(fpr)*100:.1f}% of non-stone slices score >= 0.5 "
           f"({min(fpr9)*100:.1f}-{max(fpr9)*100:.1f}% >= 0.9). (b) Pseudo-volumes built from the same test folds: 3 "
           f"slices of a stone patient diluted with non-stone slices of other test patients of the same fold up to B "
           f"slices; non-stone bags of B non-stone slices; rule thresholds from validation bags built the same way. On "
           f"the curated bags every length-normalised rule is near-perfect, but at {worst.witness_pct.iloc[0]:.1f}% "
           f"stone slices the mean rule falls to AUC {worst.loc['mean', 'AUC']:.3f} while top-3 keeps "
           f"{worst.loc['top3', 'AUC']:.3f} and max {worst.loc['max', 'AUC']:.3f}. Negative slices come from other "
           f"patients and the release contains only kidney-level slices, so this is a sensitivity analysis, not a "
           f"clinical estimate.")
    return fig, cap


# training curves
def _hist_runs(S, prefix):
    d = S.res / "histories"
    if not d.exists():
        return {}
    out = {}
    for p in sorted(d.glob(f"{prefix}_s*_f*.csv")):
        try:
            sd, fd = p.stem.split("_s")[-1].split("_f")
            out[(int(sd), int(fd))] = pd.read_csv(p)
        except Exception:
            continue
    return out


def fig_training(S):
    ks = _hist_runs(S, "kspaf")
    if not ks:
        raise Skip("missing Results/histories/kspaf_s*_f*.csv")
    t17b = S.table("17b")
    coll = set()
    if t17b is not None:
        for r in t17b[t17b.Collapsed.astype(str) == "True"].itertuples():
            coll.add((r.Arm, int(r.seed), int(r.fold)))
    arms = [("abl_A6", "A6 no augmentation"), ("abl_A8", "A8 one block per stage")]
    fig, ax = plt.subplots(1, 3, figsize=(DOUBLE, 2.2))
    for (sd, fd), h in ks.items():
        ax[0].plot(h.epoch, h.train_loss, color=C["baseline"], lw=0.6, alpha=0.45)
        ax[0].plot(h.epoch, h.val_loss, color=C["proposed"], lw=0.6, alpha=0.45)
        ax[1].plot(h.epoch, h.val_auc, color=C["proposed"], lw=0.6, alpha=0.55)
        ax[1].plot(h.epoch.iloc[-1], h.val_auc.iloc[-1], "o", ms=1.8, color=C["proposed"])
    ax[0].plot([], [], color=C["baseline"], label="training"); ax[0].plot([], [], color=C["proposed"], label="validation")
    ax[0].set_ylim(0, 1.2); ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Cross-entropy loss")
    ax[0].legend(loc="upper right"); ax[0].set_title(f"KS-PAF-Net, {len(ks)} runs", fontsize=7)
    ax[1].set_xlabel("Epoch"); ax[1].set_ylabel("Validation slice AUC")
    ax[1].set_ylim(0.4, 1.01); ax[1].set_title("KS-PAF-Net (5 folds x 3 seeds)", fontsize=7)
    ncol = 0
    for (pre, name), col in zip(arms, (C["ablation"], C["accent2"])):
        for (sd, fd), h in _hist_runs(S, pre).items():
            bad = (name, sd, fd) in coll
            ax[2].plot(h.epoch, h.val_auc, color=C["stone"] if bad else col, lw=1.0 if bad else 0.55,
                       alpha=1 if bad else 0.5, zorder=3 if bad else 2)
            ncol += bad
        ax[2].plot([], [], color=col, lw=0.8, label=name)
    ax[2].plot([], [], color=C["stone"], lw=1.0, label=f"collapsed run (n = {ncol})")
    ax[2].set_xlabel("Epoch"); ax[2].set_ylabel("Validation slice AUC"); ax[2].set_ylim(0.2, 1.01)
    ax[2].set_title("Ablations A6 and A8", fontsize=7); ax[2].legend(loc="lower right", fontsize=7)
    letters(ax)
    fin = [h.val_auc.max() for h in ks.values()]
    cap = (f"Training dynamics. (a) Training and validation loss of KS-PAF-Net for all {len(ks)} runs (5 folds x "
           f"{len({k[0] for k in ks})} seeds); runs stop early on validation AUC. (b) Validation slice AUC per run; "
           f"best value {min(fin):.3f}-{max(fin):.3f}. (c) The two ablations with a significant drop: the runs flagged "
           f"as collapsed in Table 17b never learn (validation AUC near chance), so part of the A8 drop is "
           f"optimisation instability rather than capacity.")
    return fig, cap


# body crop
def build_crop_figdata(boxes_csv, paths, out_dir, size=512):
    from PIL import Image as _I
    bx = pd.read_csv(boxes_csv).set_index("Filename")
    imgs, rows = [], []
    for site, p in paths.items():
        p = Path(p)
        if p.name not in bx.index:
            continue
        im = _I.open(p).convert("L")
        w, h = im.size
        s = size / max(w, h)
        t = im.resize((max(1, round(w * s)), max(1, round(h * s))), _I.BICUBIC)
        canvas = _I.new("L", (size, size), 0)
        ox, oy = (size - t.size[0]) // 2, (size - t.size[1]) // 2
        canvas.paste(t, (ox, oy))
        b = bx.loc[p.name]
        imgs.append(np.asarray(canvas, np.uint8))
        rows.append(dict(Filename=p.name, Hospital=site, raw_w=w, raw_h=h, x0=b.x0 * s + ox, y0=b.y0 * s + oy,
                         x1=b.x1 * s + ox, y1=b.y1 * s + oy, ix0=ox, iy0=oy, ix1=ox + t.size[0], iy1=oy + t.size[1]))
    if imgs:
        out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_dir / "crop_raw_img.npy", np.stack(imgs))
        pd.DataFrame(rows).to_csv(out_dir / "crop_raw.csv", index=False)
    return len(imgs)


def fig_body_crop(S):
    imgs = need(S.npy("crop_raw_img.npy"), "Results/figdata/crop_raw_img.npy (v2.3.10)")
    info = need(S.csv("crop_raw.csv", "fd"), "crop_raw.csv")
    t4 = S.table("4")
    n = len(info)
    fig, ax = plt.subplots(2, n, figsize=(DOUBLE, DOUBLE / n * 2 + 0.35), squeeze=False,
                           gridspec_kw=dict(wspace=0.04, hspace=0.1))
    for k, q in enumerate(info.itertuples()):
        a = ax[0, k]
        a.imshow(imgs[k], cmap="gray", vmin=0, vmax=255)  # whole export, padded to a square canvas
        a.add_patch(Rectangle((q.ix0, q.iy0), q.ix1 - q.ix0, q.iy1 - q.iy0, fill=False, ec=C["neutral"], lw=0.4,
                              ls=(0, (2, 2))))
        a.add_patch(Rectangle((q.x0, q.y0), q.x1 - q.x0, q.y1 - q.y0, fill=False, ec="#39D353", lw=0.9))
        a.set_title(f"{SITE_LONG.get(q.Hospital, q.Hospital)}: stored {q.raw_w} x {q.raw_h} px", fontsize=7)
        b = ax[1, k]
        cr = imgs[k][int(round(q.y0)):int(round(q.y1)), int(round(q.x0)):int(round(q.x1))]
        hh, ww = cr.shape
        sq = np.zeros((max(hh, ww), max(hh, ww)), np.uint8)
        sq[(len(sq) - hh) // 2:(len(sq) - hh) // 2 + hh, (len(sq) - ww) // 2:(len(sq) - ww) // 2 + ww] = cr
        b.imshow(sq, cmap="gray", vmin=0, vmax=255)
        cw, ch = None, None
        if t4 is not None and q.Hospital in set(t4.Hospital):
            r = t4.set_index("Hospital").loc[q.Hospital]
            cw, ch = int(r.crop_w), int(r.crop_h)
        b.set_title(f"body crop" + (f" (site mean {cw} x {ch} px)" if cw else ""), fontsize=7)
        for x in (a, b):
            x.set_xticks([]); x.set_yticks([]); x.grid(False)
            for sp in x.spines.values():
                sp.set_visible(False)
    ax[0, 0].set_ylabel("Released export", fontsize=7); ax[1, 0].set_ylabel("Model input region", fontsize=7)
    cap = ("Body-region cropping. Top: one released export per site (dashed: image border, shown on a common "
           "square canvas) with the automatically found body box (green); exports differ in canvas size, margins "
           "and table position between sites. "
           "Bottom: the cropped region that is resized to the network input. Removing this step (ablation A1) "
           "lowered patient Macro-F1 in every seed (Table 17c).")
    return fig, cap


FIGURES = [
    ("Fig00_study_flow", fig_flow),
    ("Fig01_cohort", fig_cohort), ("Fig02_samples", fig_samples), ("Fig03_duplicate_audit", fig_duplicates),
    ("Fig04_annotation_reliability", fig_annotation), ("Fig05_baselines_ablation", fig_baselines),
    ("Fig06_fusion_rules", fig_fusion), ("Fig07_loho_slice_budget", fig_loho_budget),
    ("Fig08_xai_localisation", fig_xai), ("Fig09_gradcam_examples", fig_gradcam),
    ("Fig10_attention", fig_attention), ("Fig11_external", fig_external),
    ("FigS1_calibration", fig_calibration), ("FigS2_patient_roc", fig_patient_roc),
    ("FigS3_external_duplicates", fig_external_duplicates),
    ("FigS4_witness_rate", fig_witness), ("FigS5_training_curves", fig_training),
    ("FigS6_body_crop", fig_body_crop),
]


def make_all(res_dir, meta_dir=None, out_dir=None, only=None, png=True, tiff=False):
    S = Store(res_dir, meta_dir)
    out = Path(out_dir) if out_dir else Path(res_dir).parent / "Figures_journal"
    out.mkdir(parents=True, exist_ok=True)
    S.tables = out / "tables"
    log, caps = [], ["# Draft figure captions (numbers read from the result files)\n"]
    with plt.rc_context(RC):
        for name, fn in FIGURES:
            if only and not any(o in name for o in only):
                continue
            try:
                fig, cap = fn(S)
                fig.savefig(out / f"{name}.pdf")
                if png:
                    fig.savefig(out / f"{name}.png", dpi=600)
                if tiff:
                    fig.savefig(out / f"{name}.tif", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
                w, h = fig.get_size_inches()
                plt.close(fig)
                log.append((name, "ok", f"{w*25.4:.0f} x {h*25.4:.0f} mm"))
                caps.append(f"**{name}.** {cap}\n")
            except Skip as e:
                log.append((name, "skipped", str(e)))
            except Exception as e:
                plt.close("all")
                log.append((name, "ERROR", f"{type(e).__name__}: {e}"))
    (out / "figure_captions.md").write_text("\n".join(caps), encoding="utf-8")
    print(f"Journal figures -> {out}")
    for n, s, m in log:
        print(f"  {n:<32} {s:<8} {m}")
    return log


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    import argparse
    ap = argparse.ArgumentParser(description="KS-PAF journal figures from saved result files")
    ap.add_argument("root", help="run folder holding Results/ and Metadata/ (or the Results folder itself)")
    ap.add_argument("out", nargs="?", default=None, help="output folder (default: <root>/Figures_journal)")
    ap.add_argument("--only", nargs="*", default=None, help="draw only figures whose name contains one of these")
    ap.add_argument("--tiff", action="store_true", help="also write 600 dpi LZW TIFF")
    ap.add_argument("--meta", default=None, help="Metadata folder (default: <root>/../Metadata)")
    a = ap.parse_args()
    root = Path(a.root)
    res = root / "Results" if (root / "Results").exists() else root
    make_all(res, Path(a.meta) if a.meta else res.parent / "Metadata", a.out, only=a.only, tiff=a.tiff)
