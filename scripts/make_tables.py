"""Write the number tables of the paper as LaTeX files, straight from the saved results.

    pip install numpy pandas
    python scripts/make_tables.py

Output: paper/tables/*.tex. No number in these tables is typed by hand.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES, OUT = ROOT / "results", ROOT / "paper" / "tables"
TAG = "d224a5b6"
NAME = {"frangi": "Frangi filter", "medsam_zero": "MedSAM, zero-shot", "medsam_fair": "MedSAM, frozen", "medsam_lora": "MedSAM, LoRA",
        "unet": "U-Net (image + map)", "unet_image": "U-Net (image only)"}
SHOW = {"CHASE": r"CHASE\_DB1"}


def write(name, columns, head, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    body = "\n".join(r if r.startswith("\\") else r + r" \\" for r in rows)
    (OUT / f"{name}.tex").write_text(f"% made by scripts/make_tables.py\n\\begin{{tabular}}{{{columns}}}\n\\toprule\n{head} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n")
    print("saved", name)


def by_dataset(d, keys, metrics):
    """Mean over images in each dataset, then over the datasets."""
    return d.groupby(keys + ["dataset"])[metrics].mean().groupby(keys).mean()


def main_table(path, name, sets, hide_hrf_betti):
    d = pd.read_csv(path); m = ["dice", "cldice", "b0_err", "connected", "covered", "thin"]
    per = d[d.method == "base"].groupby(["dataset", "model", "seed"])[m].mean()
    mean, sd = per.groupby(["dataset", "model"]).mean(), per.groupby(["dataset", "model"]).std()
    rows = []
    for i, s in enumerate(sets):
        if i: rows.append(r"\addlinespace")
        best = {q: mean.loc[s][q].max() for q in ("dice", "cldice")}
        for k in NAME:
            r, e, c = mean.loc[(s, k)], sd.loc[(s, k)], []
            for q in ("dice", "cldice"):
                t = f"{r[q]:.3f}"; t = rf"\textbf{{{t}}}" if round(r[q], 3) == round(best[q], 3) else t
                c.append(t + ("" if pd.isna(e[q]) else rf" $\pm$ {e[q]:.3f}"))
            c.append("--" if s == "HRF" and hide_hrf_betti else f"{r.b0_err:.1f}")
            c += [f"{r[q]:.1f}" for q in ("connected", "covered", "thin")]
            rows.append(" & ".join([SHOW.get(s, s) if k == "frangi" else "", NAME[k], *c]))
    write(name, "llllrrrr", r"Dataset & Model & Dice & clDice & Betti-0 & Connected & Found & Thin", rows)


main_table(RES / "v6" / f"v6_scores_{TAG}.csv", "main_768", ["FIVES", "DRIVE", "STARE", "CHASE", "HRF"], True)
main_table(RES / "v7" / f"v7_scores_original_size_{TAG}.csv", "main_full_size", ["DRIVE", "STARE", "CHASE", "HRF"], False)

d = pd.read_csv(RES / "v6" / f"v6_poor_{TAG}.csv"); b = by_dataset(d, ["model", "level"], ["dice", "covered"])
write("poor_images", "lrrrrrr", r"Model & Clean & Level 1 & Level 2 & Level 3 & Level 4 & Found at level 4 (\%)",
      [" & ".join([NAME[k], *[f"{b.loc[(k, i), 'dice']:.3f}" for i in range(5)], f"{b.loc[(k, 4), 'covered']:.1f}"]) for k in list(NAME)[2:]])

c = pd.read_csv(RES / "v6" / f"v6_cost_{TAG}.csv")
write("cost", "lrrrr", r"Model & Trained (M) & All (M) & Time (s) & Memory (GB)",
      [f"{r.model.replace(' encoder', '')} & {r.trained_M:.2f} & {r.total_M:.2f} & {r.seconds_per_image:.2f} & {r.peak_GB:.2f}" for r in c.itertuples()])

# Version 1: test-time adaptation
d = pd.read_csv(RES / "v1" / "scores_25ce8114.csv"); b = by_dataset(d, ["method"], ["dice", "cldice", "b0_err", "b1_err"])
n = by_dataset(pd.read_csv(RES / "v1" / "next_step_25ce8114.csv"), ["method"], ["dice", "cldice", "b0_err", "b1_err"])
A = {"frangi": "Frangi filter", "zeroshot_box": "MedSAM, zero-shot, box from the label", "zeroshot_auto": "MedSAM, zero-shot, automatic prompts", "source": "Trained decoder, one view",
     "flip_avg": "Trained decoder, flip average", "tta_entropy": "+ adaptation: entropy", "tta_dice": "+ adaptation: Dice consistency", "tta_topo_noph": "+ adaptation: Dice + soft clDice", "tta_topo": "+ adaptation: Dice + soft clDice + homology"}
row = lambda t, r: f"{t} & {r.dice:.3f} & {r.cldice:.3f} & {r.b0_err:.1f} & {r.b1_err:.1f}"
write("v1_adaptation", "lrrrr", "Method & Dice & clDice & Betti-0 & Betti-1", [row(t, b.loc[k]) for k, t in A.items()] + [r"\addlinespace",
      row("Flip average, small pieces deleted", n.loc["flip_avg + clean"]), row("Homology adaptation, small pieces deleted", n.loc["tta_topo + clean"]),
      row("Flip average, no point prompts", n.loc["no point prompts"]), row("Flip average, empty mask prompt", n.loc["blank mask prompt"])])

# Version 2: gap repair with one MedSAM model
t = pd.read_csv(RES / "v2" / "v2_table_de95a597.csv"); t = t[t.dataset != "FIVES"]
g, s = t.groupby("method")[["dice", "cldice", "b0_err"]].mean(), t.groupby("method")[["true_links", "false_links"]].sum()
cuts = pd.read_csv(RES / "v2" / "v2_cuts_de95a597.csv"); cuts = cuts[cuts.dataset != "FIVES"].groupby("method")[["cuts", "restored"]].sum()
B = {"base_no_points": "No repair, trained without points", "base": "No repair", "closing": "Morphological closing", "draw_path": "Draw every gap path", "reprompt_all": "Re-prompt at every gap", "reprompt": "Re-prompt at filtered gaps"}
write("v2_repair", "lrrrrrr", "Method & Dice & clDice & Betti-0 & Links & Real & Cuts restored",
      [f"{x} & {g.dice[k]:.3f} & {g.cldice[k]:.3f} & {g.b0_err[k]:.1f} & " + (f"{s.loc[k].sum()} & {100 * s.true_links[k] / s.loc[k].sum():.0f}\\%" if s.loc[k].sum() else "0 & --") + " & " + (f"{cuts.restored[k]} of {cuts.cuts[k]}" if k in cuts.index else "--") for k, x in B.items()])

# Versions 4 and 5: the same repair on two models
v4 = pd.read_csv(RES / "v4" / f"v4_scores_{TAG}.csv"); m = ["dice", "cldice", "b0_err", "connected", "covered"]
v4 = by_dataset(v4[v4.dataset != "FIVES"], ["model", "method"], m); fair = by_dataset(pd.read_csv(RES / "v5" / f"v5_fair_medsam_{TAG}.csv"), ["method"], m); rows = []
for title, x in (("MedSAM, frozen, 12{,}000 tiles (3 seeds)", v4.loc["medsam"]), ("MedSAM, frozen, 32{,}000 tiles (1 seed)", fair), ("U-Net (image + map), 32{,}000 tiles (3 seeds)", v4.loc["unet"])):
    if rows: rows.append(r"\addlinespace")
    rows.append(rf"\multicolumn{{6}}{{l}}{{\textit{{{title}}}}} \\")
    rows += [f"\\quad {n}".replace("\\quad", "~~") + f" & {x.dice[k]:.3f} & {x.cldice[k]:.3f} & {x.b0_err[k]:.1f} & {x.connected[k]:.1f} & {x.covered[k]:.1f}" for k, n in (("base", "No repair"), ("closing", "Closing"), ("length", "Short gaps first"), ("evidence", "Classifier"))]
write("v4_two_models", "lrrrrr", "Repair & Dice & clDice & Betti-0 & Connected & Found", rows)

# Version 5: each kind of damage
t = pd.read_csv(RES / "v5" / f"v5_table_{TAG}.csv"); rows = []
for kind, level, x in (("clean", 0, "None"), ("blur only", 3, "Blur only, level 3"), ("low contrast only", 3, "Low contrast only, level 3"), ("noise only", 3, "Noise only, level 3"), ("poor scan", 3, "All three, level 3"), ("poor scan", 4, "All three, level 4")):
    q = t[(t.kind == kind) & (t.level == level)].set_index("method"); a, e = q.loc["base"], q.loc["evidence"]
    rows.append(f"{x} & {a.dice:.3f} & {a.covered:.1f} & {a.connected:.1f} & {e.connected:.1f} & {e['links_real_%']:.0f}\\%")
write("v5_damage", "lrrrrr", "Damage & Dice & Found & Connected & Connected, repaired & Links that are real", rows)
