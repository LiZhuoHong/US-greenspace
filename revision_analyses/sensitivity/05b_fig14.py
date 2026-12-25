"""Figure of Supplementary Note 5: how far the phenological and leaf-type subclasses of the tree class can be trusted."""
import os, sys; _HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); import config
import json, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from nature_style import *
warnings.filterwarnings("ignore")
EXP = config.WORK; F = EXP + "fig/"; TB = EXP + "out/tables/"
H = json.load(open(TB + "type_headline.json")); ST = json.load(open(TB + "street_headline.json")); P = pd.read_csv(TB + "phenology_by_city.csv"); CA = pd.read_csv(TB + "class_area_by_city_km2.csv").set_index("city"); SC = pd.read_csv(TB + "street_tree_by_city.csv")
C_DEC, C_EVG, C_MIX = "#81BF3B", "#2F6B3A", "#B9A7D6"; D_ = "#4C7300"
fig, axs = plt.subplots(2, 3, figsize=(W2, 124 * MM))
# a: composition of our tree area inside NLCD forest types
ax = axs[0, 0]; rows = []
for code, lab in (("41", "Deciduous\nforest"), ("42", "Evergreen\nforest"), ("43", "Mixed\nforest")):
    dec = P[f"{code}_dbt"].sum() + P[f"{code}_dnt"].sum(); evg = P[f"{code}_ebt"].sum() + P[f"{code}_ent"].sum(); mix = P[f"{code}_mixed"].sum(); t = dec + evg + mix; rows.append((lab, 100 * dec / t, 100 * evg / t, 100 * mix / t, t * 900 / 1e6))
left = np.zeros(3)
for k, (col, lab) in enumerate(((C_DEC, "Deciduous"), (C_EVG, "Evergreen"), (C_MIX, "Mixed"))):
    v = np.array([r[k + 1] for r in rows]); ax.barh(range(3), v, left=left, color=col, height=0.62, label=lab, **EDGE)
    for i, x in enumerate(v):
        if x >= 8: ax.text(left[i] + x / 2, i, f"{x:.0f}", ha="center", va="center", fontsize=6, color="white" if col == C_EVG else INK)
    left += v
ax.set_yticks(range(3)); ax.set_yticklabels([r[0] for r in rows]); ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel("Share of the tree area in our map (%)"); ax.set_ylabel("NLCD class of the 30-m pixel")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=1.0, columnspacing=1.0, frameon=False); tag(ax, "a", "", off=0)
# b: agreement with GLC_FCS10 and with street-tree inventories, against the share of the most common class
ax = axs[0, 1]; g = np.array(H["glc_phen_km2"])[:2, :2]; gl = np.array(H["glc_leaf_km2"])
items = [("Phenology\n(GLC)", 100 * H["glc_phen_agree_excl_mixed"], 100 * g.sum(1).max() / g.sum()), ("Leaf type\n(GLC)", 100 * H["glc_leaf_agree"], 100 * gl.sum(1).max() / gl.sum()),
         ("Phenology\n(inventory)", 100 * ST["maj"]["phenology"]["overall"], 100 * ST["maj"]["phenology"]["majority_baseline"]), ("Leaf type\n(inventory)", 100 * ST["maj"]["leaf"]["overall"], 100 * ST["maj"]["leaf"]["majority_baseline"])]
x = np.arange(4); ax.bar(x - 0.19, [i[1] for i in items], 0.36, color=C_TREE, label="Agreement of our map", **EDGE); ax.bar(x + 0.19, [i[2] for i in items], 0.36, color="#d9d9d9", label="Share of the most common class", **EDGE)
for xi, it in zip(x, items):
    ax.text(xi - 0.19, it[1] + 1.5, f"{it[1]:.0f}", ha="center", fontsize=6); ax.text(xi + 0.19, it[2] + 1.5, f"{it[2]:.0f}", ha="center", fontsize=6)
ax.set_xticks(x); ax.set_xticklabels([i[0] for i in items], fontsize=5.6); ax.set_ylim(0, 132); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("Share of area or of trees (%)"); ax.legend(loc="upper left", ncol=1, labelspacing=0.25); tag(ax, "b", "")
# c: recall by class for street trees
ax = axs[0, 2]; ph = ST["maj"]["phenology"]; lf = ST["maj"]["leaf"]; labs = ["Deciduous", "Evergreen", "Broadleaf", "Needleleaf"]; v = [100 * ph["recall"][0], 100 * ph["recall"][1], 100 * lf["recall"][0], 100 * lf["recall"][1]]
ax.bar(range(4), v, 0.6, color=[C_DEC, C_EVG, C_DEC, C_EVG], **EDGE)
for i, y in enumerate(v): ax.text(i, y + 1.5, f"{y:.0f}", ha="center", fontsize=6)
ax.axhline(50, color=INK, lw=0.5, ls=(0, (3, 2))); ax.set_xticks(range(4)); ax.set_xticklabels(labs, fontsize=5.8); ax.set_ylim(0, 100); ax.set_ylabel("Inventoried trees given the same class (%)"); ax.set_xlabel("Class in the inventory"); tag(ax, "c", "")
# d, e: city-level shares, inventory against map
for ax, xr, yr, lab, let in ((axs[1, 0], "ref_evg_share", "pred_evg_share", "evergreen", "d"), (axs[1, 1], "ref_needle_share", "pred_needle_share", "needleleaf", "e")):
    d = SC[(SC.n_phen >= 500)]; s = 6 + 26 * np.sqrt(d.n / d.n.max()); ax.scatter(100 * d[xr], 100 * d[yr], s=s, facecolor=C_TREE, edgecolor=D_, linewidth=0.4, alpha=0.9); ax.plot([0, 100], [0, 100], color=INK, lw=0.5, ls=(0, (3, 2)))
    ax.set_xlim(-3, 103); ax.set_ylim(-3, 103); ax.set_box_aspect(1); ax.set_xlabel(f"Share of {lab} trees, inventory (%)"); ax.set_ylabel(f"Share of {lab} trees, our map (%)")
    ax.text(0.97, 0.22, f"r = {np.corrcoef(d[xr], d[yr])[0, 1]:.2f}\nn = {len(d)} cities", transform=ax.transAxes, va="top", ha="right", fontsize=6); tag(ax, let, "")
# f: share of the tree area held by the largest subclass in each city
ax = axs[1, 2]; T = CA[["EBT", "DBT", "ENT", "DNT", "mixed"]]; top = 100 * T.max(1) / T.sum(1); mx = 100 * T["mixed"] / T.sum(1)
ax.hist(top, bins=np.arange(20, 101, 5), color=C_TREE, **EDGE); ax.set_xlabel("Tree area in the largest subclass (%)"); ax.set_ylabel("Number of cities"); ax.set_xlim(20, 100); ax.set_ylim(0, 40)
ax.text(0.04, 0.97, f"> 80% in {(top > 80).sum()} cities\n> 90% in {(top > 90).sum()} cities", transform=ax.transAxes, va="top", fontsize=6); tag(ax, "f", "")
fig.tight_layout(w_pad=1.6, h_pad=1.8); fig.savefig(F + "fig14_a_subclasses.png"); fig.savefig(F + "fig14_a_subclasses.pdf")
json.dump(dict(nlcd=[dict(cls=r[0].replace("\n", " "), dec=r[1], evg=r[2], mix=r[3], km2=r[4]) for r in rows], top80=int((top > 80).sum()), top90=int((top > 90).sum()), mixed_lt1=int((mx < 1).sum()), mixed_gt10=int((mx > 10).sum()), mixed_median=float(mx.median()),
               n_scatter=int((SC.n_phen >= 500).sum()), r_evg=float(np.corrcoef(SC[SC.n_phen >= 500].ref_evg_share, SC[SC.n_phen >= 500].pred_evg_share)[0, 1]), r_needle=float(np.corrcoef(SC[SC.n_phen >= 500].ref_needle_share, SC[SC.n_phen >= 500].pred_needle_share)[0, 1]),
               glc_base_phen=float(g.sum(1).max() / g.sum()), glc_base_leaf=float(gl.sum(1).max() / gl.sum())), open(TB + "fig14_numbers.json", "w"), indent=1); print(open(TB + "fig14_numbers.json").read())
