"""Rebuild the main tables and the two main HRF tests from the saved scores.

No GPU, no images and no Google Drive are needed:
    pip install numpy pandas scipy
    python scripts/check_results.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

RESULTS = Path(__file__).resolve().parent.parent / "results"
FILES = {
    "Planned scoring (768 pixels)": RESULTS / "v6" / "v6_scores_d224a5b6.csv",
    "Full-size labels (added after HRF was opened)": RESULTS / "v7" / "v7_scores_original_size_d224a5b6.csv",
}
NAMES = {
    "frangi": "Frangi filter",
    "medsam_zero": "MedSAM, zero-shot",
    "medsam_fair": "MedSAM, frozen encoder",
    "medsam_lora": "MedSAM, LoRA encoder",
    "unet": "U-Net (image + map)",
    "unet_image": "U-Net (image only)",
}
METRICS = ["dice", "cldice", "b0_err", "connected", "covered", "thin"]
MAIN_TESTS = [("medsam_lora", "unet"), ("medsam_fair", "unet")]


def bootstrap(x, n=5000):
    rng = np.random.default_rng(0)
    means = rng.choice(x, (n, len(x))).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(np.minimum(1, p[order] * np.arange(len(p), 0, -1)))
    out = np.empty_like(adjusted)
    out[order] = adjusted
    return out


def main():
    pd.set_option("display.width", 160)
    for title, path in FILES.items():
        d = pd.read_csv(path, dtype={"id": str})
        d = d[d.method == "base"]                       # after the simple clean-up
        print(f"\n=== {title} ===\n")
        seeds = d.groupby(["dataset", "model", "seed"])[METRICS].mean()
        table = seeds.groupby(["dataset", "model"]).mean()
        order = [(s, m) for s in ["FIVES", "DRIVE", "STARE", "CHASE", "HRF"] for m in NAMES if (s, m) in table.index]
        print(table.loc[order].rename(index=NAMES).round(3).to_string())

        hrf = d[d.dataset == "HRF"].groupby(["id", "model"]).cldice.mean().unstack()
        diffs = [(hrf[a] - hrf[b]).to_numpy() for a, b in MAIN_TESTS]
        ps = holm([wilcoxon(x).pvalue for x in diffs])
        print(f"\nMain tests on HRF, clDice, {len(hrf)} images")
        for (a, b), x, p in zip(MAIN_TESTS, diffs, ps):
            low, high = bootstrap(x)
            print(f"  {NAMES[a]} minus {NAMES[b]}: {x.mean():+.4f} (95% CI {low:+.4f} to {high:+.4f}), Holm p = {p:.2g}")


if __name__ == "__main__":
    main()
