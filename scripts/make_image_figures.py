"""Draw the two figures that need files from your Google Drive.

fig3_typical_hrf   needs the prepared HRF images and the saved probability maps
figA7_training     needs the model checkpoints, and torch

Run it in Colab after notebooks 02, 04, 05 and 06, with Drive connected. No GPU is needed:
    !python scripts/make_image_figures.py /content/drive/MyDrive/topo_tta_medsam

Output: paper/figures/*.png (300 dpi).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.measure import label
from skimage.morphology import skeletonize

ROOT = Path(__file__).resolve().parent.parent
RES, OUT, TAG = ROOT / "results", ROOT / "paper" / "figures", "d224a5b6"
NAME = {"medsam_zero": "MedSAM, zero-shot", "medsam_fair": "MedSAM, frozen encoder", "medsam_lora": "MedSAM, LoRA encoder",
        "unet": "U-Net (image + map)", "unet_image": "U-Net (image only)"}
COLOR = {"medsam_fair": "#6FA8DC", "medsam_lora": "#1F3F8E", "unet": "#C2571A", "unet_image": "#E3A04F"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "legend.frameon": False, "savefig.dpi": 300,
                     "savefig.bbox": "tight", "figure.constrained_layout.use": True})


def clean_up(mask, fov, k, edge):
    """Delete pieces smaller than k pixels, then pieces that run along the border of the retina."""
    lab = label(mask, connectivity=2); n = np.bincount(lab.ravel()); n[0] = 0
    mask = (n >= max(k, 1))[lab]
    if not edge:
        return mask
    depth = ndi.distance_transform_edt(np.pad(fov, 1))[1:-1, 1:-1]; lab = label(mask, connectivity=2)
    n = np.bincount(lab.ravel()); near = np.bincount(lab.ravel(), weights=(depth <= edge).ravel())
    bad = near >= .8 * n; bad[0] = False
    return mask & ~bad[lab]


def cldice(pred, gt):
    sp, sg = skeletonize(pred), skeletonize(gt)
    a, b = (sp & gt).sum() / max(sp.sum(), 1), (sg & pred).sum() / max(sg.sum(), 1)
    return 2 * a * b / max(a + b, 1e-9)


def typical_hrf(drive):
    """The HRF image on which the U-Net (image + map) has its median clDice."""
    d = pd.read_csv(RES / "v6" / f"v6_scores_{TAG}.csv", dtype={"id": str})
    v = d[(d.dataset == "HRF") & (d.model == "unet") & (d.method == "base")].groupby("id").cldice.mean()
    pid = (v - v.median()).abs().idxmin()
    settings = json.loads((RES / "v6" / f"v6_HRF_LOCK_{TAG}.json").read_text())["settings"]
    with np.load(drive / "cache" / "HRF_768_v2" / f"{pid}.npz") as z:
        img, gt, fov = z["img"], z["gt"], z["fov"]
    fig, ax = plt.subplots(2, 3, figsize=(6.5, 4.7)); ax = ax.ravel()
    ax[0].imshow(img); ax[0].set_title(f"HRF {pid}")
    for a, k in zip(ax[1:], NAME):
        with np.load(drive / "cache" / f"v4_maps_{k}_s0_{TAG}" / f"HRF_{pid}.npz") as z:
            p = z["p"].astype(np.float32) / 255
        s = settings[f"{k}_0"]; m = clean_up((p > .5) & fov, fov, s["K"], s["edge"])
        o = np.zeros((*gt.shape, 3), np.uint8); o[m & gt] = 255; o[m & ~gt] = (230, 60, 50); o[~m & gt] = (70, 130, 255)
        a.imshow(o); a.set_title(f"{NAME[k]}\nclDice {cldice(m, gt):.3f}")
    for a in ax: a.axis("off")
    fig.savefig(OUT / "fig3_typical_hrf.png"); plt.close(fig); print("saved fig3_typical_hrf, image", pid)


def training(drive):
    """Training loss of every model and seed."""
    import torch
    files = {"medsam_fair": "v5_medsam_fair_s{}_*.pt", "medsam_lora": "v6_medsam_lora8_s{}_*.pt", "unet": "v4_unet_s{}_*.pt", "unet_image": "v6_unet_image_s{}_*.pt"}
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    for k, pattern in files.items():
        for s in range(3):
            found = sorted((drive / "checkpoints").glob(pattern.format(s)))
            if len(found) != 1:
                sys.exit(f"Expected one checkpoint for {k}, seed {s}, but found {len(found)}: {[f.name for f in found]}")
            h = torch.load(found[0], map_location="cpu", weights_only=True)["hist"]
            ax.plot(np.linspace(0, 100, len(h)), pd.Series(h).rolling(100, min_periods=1).mean(), color=COLOR[k], ls=["-", "--", ":"][s], lw=1, label=NAME[k] if s == 0 else None)
    ax.set_ylim(top=1.2); ax.set_xlabel("training progress (%)"); ax.set_ylabel("loss (100-step mean)"); ax.spines[["top", "right"]].set_visible(False); ax.legend()
    fig.savefig(OUT / "figA7_training.png"); plt.close(fig); print("saved figA7_training")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    drive = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
    typical_hrf(drive); training(drive)
