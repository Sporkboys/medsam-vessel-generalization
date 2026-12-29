"""Draw every chart of the paper from the saved result files.

No GPU, no images and no Google Drive are needed:
    pip install numpy pandas matplotlib
    python scripts/make_figures.py            # all charts
    python scripts/make_figures.py fig1 figA3 # only some of them

Output: paper/figures/*.pdf (vector, for LaTeX) and *.png (300 dpi).
The two figures that need dataset images or model checkpoints are in make_image_figures.py.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES, OUT = ROOT / "results", ROOT / "paper" / "figures"
TAG = "d224a5b6"
WIDTH = 6.5                                   # text width of the paper, inches

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
    "lines.markersize": 4, "lines.linewidth": 1.2, "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42,
    "figure.constrained_layout.use": True, "axes.axisbelow": True,
})
NAME = {"frangi": "Frangi filter", "medsam_zero": "MedSAM, zero-shot", "medsam_fair": "MedSAM, frozen",
        "medsam_lora": "MedSAM, LoRA", "unet": "U-Net (image + map)", "unet_image": "U-Net (image only)"}
COLOR = {"frangi": "#8A8A8A", "medsam_zero": "#B9A1D8", "medsam_fair": "#6FA8DC",
         "medsam_lora": "#1F3F8E", "unet": "#C2571A", "unet_image": "#E3A04F"}
MARK = dict(zip(NAME, "osD^vP"))
TRAINED = ["medsam_fair", "medsam_lora", "unet", "unet_image"]
SETS = ["DRIVE", "STARE", "CHASE", "HRF"]
SHOW = {"CHASE": "CHASE_DB1"}
GRID = dict(color="#E6E6E6", lw=.6)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print("saved", name)


def bottom_legend(fig, ax, ncols):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncols=ncols)


def by_dataset(d, keys, metrics):
    """Mean over images in each dataset, then over the datasets."""
    return d.groupby(keys + ["dataset"])[metrics].mean().groupby(keys).mean()


def fig1():
    """Main results at 768 pixels: one dot for each seed, a line for the mean."""
    d = pd.read_csv(RES / "v6" / f"v6_scores_{TAG}.csv")
    per = d[d.method == "base"].groupby(["dataset", "model", "seed"])[["cldice", "connected", "thin"]].mean()
    sets = ["FIVES"] + SETS
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 3.5), sharey=True)
    for a, (m, t) in zip(ax, (("cldice", "clDice"), ("connected", "vessel tree connected (%)"), ("thin", "thin vessels found (%)"))):
        for i, n in enumerate(sets):
            for j, k in enumerate(NAME):
                y, v = i + (j - 2.5) * .13, per.loc[(n, k), m]
                a.scatter(v, [y] * len(v), color=COLOR[k], marker=MARK[k], s=9, label=NAME[k] if i == 0 else None)
                a.plot([v.mean()] * 2, [y - .06, y + .06], color=COLOR[k], lw=1.5)
        for i in range(len(sets) - 1):
            a.axhline(i + .5, color="#D5D5D5", lw=.6)
        a.set_xlabel(t); a.grid(axis="x", **GRID)
    ax[0].set_yticks(range(5), ["FIVES\n(same source)", "DRIVE", "STARE", "CHASE_DB1", "HRF\n(final test)"])
    ax[0].invert_yaxis()
    bottom_legend(fig, ax[0], 3); save(fig, "fig1_models")


def fig2():
    """Scores on images that were damaged on purpose (seed 0)."""
    d = pd.read_csv(RES / "v6" / f"v6_poor_{TAG}.csv")
    b = by_dataset(d, ["model", "level"], ["dice", "covered", "connected"])
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 2.4))
    for a, (m, t) in zip(ax, (("dice", "Dice"), ("covered", "vessel tree found (%)"), ("connected", "vessel tree connected (%)"))):
        for k in TRAINED:
            v = b.loc[k][m]
            a.plot(v.index, v.values, color=COLOR[k], marker=MARK[k], ls="--" if k in ("medsam_fair", "unet_image") else "-", label=NAME[k])
        a.set_xticks(range(5), ["clean", 1, 2, 3, 4]); a.set_xlabel("damage level"); a.set_ylabel(t); a.set_ylim(bottom=0); a.grid(axis="y", **GRID)
    bottom_legend(fig, ax[0], 4); save(fig, "fig2_poor_images")


def fig4():
    """Planned scoring at 768 pixels against scoring with full-size labels."""
    old = pd.read_csv(RES / "v6" / f"v6_scores_{TAG}.csv"); new = pd.read_csv(RES / "v7" / f"v7_scores_original_size_{TAG}.csv")
    old, new = [d[d.method == "base"].groupby(["dataset", "model"])[["cldice", "connected", "b0_err"]].mean() for d in (old, new)]
    fig, ax = plt.subplots(2, 4, figsize=(WIDTH, 3.7))
    for row, m, t in ((ax[0], "cldice", "clDice"), (ax[1], "b0_err", "Betti-0 error")):
        for a, n in zip(row, SETS):
            for k in ["frangi"] + TRAINED:
                a.plot([0, 1], [old.loc[(n, k), m], new.loc[(n, k), m]], color=COLOR[k], marker=MARK[k], label=NAME[k])
            a.set_xticks([0, 1], ["768 px", "full size"]); a.set_xlim(-.3, 1.3); a.grid(axis="y", **GRID)
            if m == "cldice": a.set_title(SHOW.get(n, n))
            else: a.set_ylim(bottom=0)
        row[0].set_ylabel(t)
    bottom_legend(fig, ax[0, 0], 5); save(fig, "fig4_full_size_check")


def fig5():
    """What clean-up and gap repair change in the connected share, with 95% intervals."""
    c = pd.read_csv(RES / "v6" / f"v6_comparisons_{TAG}.csv"); c = c[c.metric == "connected"]
    steps = [("clean-up", "base", "raw"), ("closing", "closing", "base"), ("short gaps first", "length", "base"), ("classifier", "evidence", "base")]
    fig, ax = plt.subplots(1, 4, figsize=(WIDTH, 2.1), sharey=True)
    for a, k in zip(ax, TRAINED):
        for off, g, col, mk, lab in ((-.14, "dev", "#8A8A8A", "s", "DRIVE, STARE and CHASE_DB1"), (.14, "HRF", "#1F3F8E", "o", "HRF")):
            for i, (_, x, y) in enumerate(steps):
                r = c[(c.group == g) & (c["first"] == f"{k} {x}") & (c.second == f"{k} {y}")].iloc[0]
                a.errorbar(r["diff"], i + off, xerr=[[r["diff"] - r.low], [r.high - r["diff"]]], fmt=mk, color=col, capsize=2, ms=3.5, lw=1, label=lab if i == 0 else None)
        a.axvline(0, color="black", ls="--", lw=.7); a.set_title(NAME[k]); a.set_xlabel("change (points)"); a.set_ylim(3.5, -.5); a.grid(axis="x", **GRID)
    ax[0].set_yticks(range(4), [s[0] for s in steps])
    bottom_legend(fig, ax[0], 2); save(fig, "fig5_steps")


def figA1():
    """Version 1: test-time adaptation, and what deleting small pieces does."""
    c = pd.read_csv(RES / "v1" / "comparison_25ce8114.csv")
    base = {"flip_avg": "no adaptation\n(flip average)", "tta_entropy": "entropy", "tta_dice": "Dice consistency", "tta_topo_noph": "topology loss\nwithout homology"}
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 2.3), width_ratios=[1, 1, 1.05])
    for a, m, t in ((ax[0], "cldice", "change in clDice"), (ax[1], "b0_err", "change in Betti-0 error")):
        for i, b in enumerate(base):
            r = c[(c.baseline == b) & (c.metric == m)].iloc[0]
            a.errorbar(r["diff"], i, xerr=[[r["diff"] - r.low], [r.high - r["diff"]]], fmt="o", color="#1F3F8E", capsize=2, lw=1)
        a.axvline(0, color="black", ls="--", lw=.7); a.set_ylim(3.5, -.5); a.set_xlabel(t); a.grid(axis="x", **GRID)
        a.set_yticks(range(4), base.values() if m == "cldice" else [""] * 4)
    ax[0].set_title("(a)", loc="left"); ax[1].set_title("(b)", loc="left")
    n = pd.read_csv(RES / "v1" / "next_step_25ce8114.csv"); v = by_dataset(n, ["method"], ["b0_err"]).b0_err
    x = ["flip_avg", "tta_topo", "flip_avg + clean", "tta_topo + clean"]
    ax[2].barh(range(4), v[x], color=["#9BB3D1", "#1F3F8E"] * 2, height=.6)
    for i, k in enumerate(x): ax[2].text(v[k] + 4, i, f"{v[k]:.0f}", va="center", fontsize=7.5)
    ax[2].set_yticks(range(4), ["no adaptation", "topology loss", "no adaptation\n+ clean-up", "topology loss\n+ clean-up"]); ax[2].invert_yaxis()
    ax[2].set_xlim(0, 270); ax[2].set_xlabel("Betti-0 error"); ax[2].set_title("(c)", loc="left")
    save(fig, "figA1_test_time_adaptation")


def figA2():
    """Version 2: four ways to close gaps with one MedSAM model."""
    t = pd.read_csv(RES / "v2" / "v2_table_de95a597.csv"); t = t[t.dataset != "FIVES"]
    keys = {"base": "no repair", "closing": "closing", "draw_path": "draw every path", "reprompt_all": "re-prompt,\nno filter", "reprompt": "re-prompt\n+ filter"}
    g = t.groupby("method")[["b0_err", "true_links", "false_links", "restored_%"]].agg({"b0_err": "mean", "true_links": "sum", "false_links": "sum", "restored_%": "mean"}).loc[list(keys)]
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 2.2), sharey=True); y = np.arange(len(g))
    ax[0].barh(y, g.b0_err, color="#6FA8DC", height=.6); ax[0].set_xlabel("Betti-0 error")
    ax[1].barh(y - .18, g.true_links, height=.34, color="#1F3F8E", label="follows the label"); ax[1].barh(y + .18, g.false_links, height=.34, color="#E3A04F", hatch="///", edgecolor="white", label="does not")
    ax[1].set_xlabel("links added on 68 images"); ax[1].legend(loc="upper right")
    ax[2].barh(y, g["restored_%"], color="#6FA8DC", height=.6); ax[2].set_xlabel("artificial cuts restored (%)")
    for i in (0, 1): ax[2].text(1.5, i, "0", va="center")
    for a, l in zip(ax, "abc"): a.set_title(f"({l})", loc="left"); a.grid(axis="x", **GRID)
    ax[0].set_yticks(y, keys.values()); ax[0].invert_yaxis(); save(fig, "figA2_gap_repair")


def figA3():
    """Version 3: how well does each method rank the same gaps?"""
    names = {"length": "gap length only", "evidence": "image evidence", "look_again": "MedSAM looks again", "reprompt": "MedSAM re-prompted", "combined": "evidence + MedSAM"}
    col = dict(zip(names, ["#8A8A8A", "#C2571A", "#B9A1D8", "#6FA8DC", "#1F3F8E"])); mk = dict(zip(names, "osDv^"))
    d = pd.read_csv(RES / "v3" / "v3_gaps_b587bd25.csv"); d = d[d.dataset != "FIVES"]; ap = pd.read_csv(RES / "v3" / "v3_ap_b587bd25.csv").set_index("method")
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.6), width_ratios=[1.25, 1])
    for k in names:
        hit = d.sort_values(f"s_{k}", ascending=False, kind="stable")["true"].astype(bool).to_numpy(); n = np.arange(1, len(hit) + 1); s = n >= 25
        ax[0].plot(n[s], 100 * (np.cumsum(hit) / n)[s], color=col[k], marker=mk[k], markevery=110, ms=3.5, label=names[k])
        i = list(names).index(k); r = ap.loc[k]
        ax[1].errorbar(r.AP, i, xerr=[[r.AP - r.low], [r.high - r.AP]], fmt=mk[k], color=col[k], capsize=2, lw=1)
    ax[0].set_xlabel("gaps accepted, best first"); ax[0].set_ylabel("links that follow the label (%)"); ax[0].legend(loc="lower left"); ax[0].grid(axis="y", **GRID); ax[0].set_ylim(50, 101)
    ax[1].set_yticks(range(5), names.values()); ax[1].invert_yaxis(); ax[1].set_xlabel("average precision"); ax[1].grid(axis="x", **GRID)
    ax[0].set_title("(a)", loc="left"); ax[1].set_title("(b)", loc="left"); save(fig, "figA3_ranking_gaps")


def figA4():
    """Version 4: the same repair on two models, three seeds each."""
    d = pd.read_csv(RES / "v4" / f"v4_scores_{TAG}.csv"); d = d[d.dataset != "FIVES"]
    g = by_dataset(d, ["model", "seed", "method"], ["connected", "b0_err"]); m = ["base", "closing", "length", "evidence"]
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.3))
    for a, q, t in ((ax[0], "connected", "vessel tree connected (%)"), (ax[1], "b0_err", "Betti-0 error")):
        for k, n, c, mk in (("medsam", "MedSAM, frozen (12,000 tiles)", "#6FA8DC", "D"), ("unet", "U-Net (32,000 tiles)", "#C2571A", "v")):
            for s in range(3): a.plot(range(4), g.loc[(k, s)].loc[m, q], color=c, marker=mk, lw=1, label=n if s == 0 else None)
        a.set_xticks(range(4), ["no repair", "closing", "short gaps\nfirst", "classifier"]); a.set_ylabel(t); a.grid(axis="y", **GRID); a.set_ylim(bottom=0 if q == "b0_err" else None)
    bottom_legend(fig, ax[0], 2); save(fig, "figA4_two_models")


def figA5():
    """Version 5: does repair help the U-Net more when images are worse?"""
    t = pd.read_csv(RES / "v5" / f"v5_table_{TAG}.csv"); c = pd.read_csv(RES / "v5" / f"v5_comparison_{TAG}.csv")
    t = t[t.kind.isin(["clean", "poor scan"])].sort_values("level"); c = c[(c.metric == "connected") & (c.comparison == "evidence - base")]
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.4))
    b, e = t[t.method == "base"], t[t.method == "evidence"]
    ax[0].plot(b.level, b.covered, color="#8A8A8A", marker="s", ls=":", label="found"); ax[0].plot(e.level, e.connected, color="#1F3F8E", marker="^", label="connected, with repair"); ax[0].plot(b.level, b.connected, color="#C2571A", marker="v", ls="--", label="connected, no repair")
    ax[0].set_ylabel("share of the vessel tree (%)"); ax[0].set_ylim(0, 100); ax[0].legend(loc="lower left")
    p = c[c.kind.isin(["clean", "poor scan"])].sort_values("level")
    ax[1].errorbar(p.level, p["diff"], yerr=[p["diff"] - p.low, p.high - p["diff"]], color="#1F3F8E", marker="o", capsize=2)
    ax[1].axhline(3, color="black", ls=":", lw=.8); ax[1].text(0, 3.08, "gain required by the rule", va="bottom", fontsize=7.5); ax[1].set_ylim(0, 3.6); ax[1].set_ylabel("gain from repair (points)")
    for a, l in zip(ax, "ab"): a.set_xticks(range(5), ["clean", 1, 2, 3, 4]); a.set_xlabel("damage level"); a.grid(axis="y", **GRID); a.set_title(f"({l})", loc="left")
    save(fig, "figA5_repair_and_damage")


def figA6():
    """Version 7: number of label pieces in every HRF image, before and after resizing."""
    d = pd.read_csv(RES / "v7" / f"v7_label_pieces_{TAG}.csv"); rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(4.2, 2.3))
    for i, n in enumerate(SETS):
        g = d[d.dataset == n]
        for off, c, col, mk, lab in ((-.17, "original", "#1F3F8E", "o", "full-size label"), (.17, "at_768", "#E3A04F", "^", "label at 768 px")):
            ax.scatter(g[c], i + off + rng.uniform(-.07, .07, len(g)), s=7, color=col, marker=mk, alpha=.6, lw=0, label=lab if i == 0 else None); ax.plot([g[c].median()] * 2, [i + off - .13, i + off + .13], color="black", lw=1.3)
    ax.set_xscale("log"); ax.set_xticks([1, 10, 100, 500], ["1", "10", "100", "500"]); ax.minorticks_off(); ax.set_yticks(range(4), [SHOW.get(n, n) for n in SETS]); ax.invert_yaxis()
    ax.set_xlabel("connected pieces in the label"); ax.grid(axis="x", **GRID); bottom_legend(fig, ax, 2); save(fig, "figA6_label_pieces")


FIGURES = {f.__name__: f for f in (fig1, fig2, fig4, fig5, figA1, figA2, figA3, figA4, figA5, figA6)}
if __name__ == "__main__":
    for name in sys.argv[1:] or FIGURES:
        FIGURES[name]()
