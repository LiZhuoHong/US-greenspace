"""Figures of Supplementary Notes 2-4: exposure (expo), acquisition dates (dates), confusion between types (misc), other products (prod)."""
import os, sys; _HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); import config
import os, json, sys, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from nature_style import *
warnings.filterwarnings("ignore")
E15 = config.W15
E24 = config.W24
EXP = config.WORK
F = EXP + "fig/"; TB = EXP + "out/tables/"
D_TREE, D_SHRUB, D_GRASS = "#4C7300", "#9C6F1C", "#A8A800"
CC = {"tree": C_TREE, "shrub": C_SHRUB, "grass": C_GRASS, "veg": "#7f7f7f"}; DC = {"tree": D_TREE, "shrub": D_SHRUB, "grass": D_GRASS, "veg": "#343434"}
G = list("ABCD"); which = sys.argv[1:] or ["expo", "dates", "misc", "prod"]


def save(fig, name):
    fig.savefig(F + name + ".png"); fig.savefig(F + name + ".pdf"); plt.close(fig); print("saved", name)


# ================================================================= exposure sensitivity (3.7, 1.7)
if "expo" in which:
    S = pd.read_csv(TB + "exposure_sensitivity_summary.csv").set_index(["cls", "variant"]); R = pd.read_csv(TB + "exposure_city_grade.csv"); A = pd.read_csv(TB + "exposure_rank_agreement_by_city.csv")
    E = pd.read_csv(TB + "exposure_edge_by_city.csv")
    VAR = ["block", "r250", "r500", "r1000", "r2000", "gauss", "exp"]; VL = ["Block only", "250 m", "500 m", "1 km", "2 km", "Gaussian\ndecay", "Exponential\ndecay"]
    RC = {"r250": "#c6dbef", "r500": "#7fb2d9", "r1000": "#000000", "r2000": "#1f4e8c", "block": "#bdbdbd", "gauss": "#C2410C", "exp": "#E8A33D"}
    fig, AX = plt.subplots(2, 3, figsize=(W2, 132 * MM)); PRT = pd.read_csv(TB + "exposure_tau_paper_rule_summary.csv").set_index(["kind", "cls", "variant"])
    # a-c: population-weighted exposure by grade for each buffer
    for j, c in enumerate(("tree", "shrub", "grass")):
        ax = AX[0, j]
        for v, lab in zip(VAR, VL):
            y = [S.loc[(c, v), f"mean_{g}"] for g in G]
            ax.plot(range(4), y, color=RC[v], lw=1.6 if v == "r1000" else 1.0, ls=(0, (3, 1.5)) if v in ("gauss", "exp") else "-", marker="o", ms=3.2 if v == "r1000" else 2.6, mec="white", mew=0.4,
                    label=lab.replace("\n", " "), zorder=5 if v == "r1000" else 3)
        ax.set_xticks(range(4)); ax.set_xticklabels(G); ax.set_xlabel("HOLC grade"); ax.set_ylabel(f"Exposure to {c} cover (%)"); ax.set_xlim(-0.25, 3.25)
        lo, hi = ax.get_ylim(); ax.set_ylim(lo - 0.04 * (hi - lo), hi + 0.04 * (hi - lo)); tag(ax, "abc"[j], {"tree": "Trees", "shrub": "Shrubs", "grass": "Grass"}[c])
        if j == 0: ax.legend(loc="upper right", handlelength=1.8, labelspacing=0.25, fontsize=5.6)
    # d: ratio D/A with 95% CI
    ax = AX[1, 0]; VS = ["Block", "250 m", "500 m", "1 km", "2 km", "Gauss.", "Exp."]; off = {"tree": -0.22, "shrub": 0.0, "grass": 0.22}
    for c in ("tree", "shrub", "grass"):
        x = np.arange(len(VAR)) + off[c]; y = np.array([S.loc[(c, v), "d_over_a"] for v in VAR]); lo = np.array([S.loc[(c, v), "d_over_a_lo"] for v in VAR]); hi = np.array([S.loc[(c, v), "d_over_a_hi"] for v in VAR])
        ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="o", ms=4, mfc=CC[c], mec=DC[c], mew=0.6, ecolor=DC[c], elinewidth=0.7, capsize=0, label={"tree": "Trees", "shrub": "Shrubs", "grass": "Grass"}[c])
    ax.axhline(1, color=INK, lw=0.5, ls=(0, (3, 2))); ax.axvspan(2.5, 3.5, color="#f2f2f2", zorder=0, lw=0)
    ax.set_xticks(range(len(VAR))); ax.set_xticklabels(VS, fontsize=5.6); ax.set_ylabel("Exposure in grade D relative to grade A"); ax.set_ylim(0.3, 1.12); ax.legend(loc="lower right", ncol=3, columnspacing=0.8, handletextpad=0.2); tag(ax, "d", "Grade D relative to grade A")
    # e: cities with a negative association between grade and exposure
    ax = AX[1, 1]; w = 0.26
    for i, c in enumerate(("tree", "shrub", "grass")):
        y = [100 * PRT.loc[("weighted", c, v), "share_neg"] for v in VAR]; ax.bar(np.arange(len(VAR)) + (i - 1) * w, y, w * 0.92, color=CC[c], **EDGE)
    ax.set_xticks(range(len(VAR))); ax.set_xticklabels(VS, fontsize=5.6); ax.set_ylabel("Cities with declining exposure, A to D (%)"); ax.set_ylim(0, 100)
    ax.axhline(50, color=INK, lw=0.5, ls=(0, (3, 2))); tag(ax, "e", "Consistency across 187 cities")
    # f: rank agreement of block exposure with the 1-km buffer
    ax = AX[1, 2]; vv = ["r250", "r500", "r2000", "gauss", "exp"]; data = [A[(A.cls == "tree") & (A.variant == v)].rho.dropna().values for v in vv]
    bp = ax.boxplot(data, widths=0.6, patch_artist=True, showfliers=False, medianprops=dict(color=INK, lw=0.8), boxprops=dict(lw=0.5), whiskerprops=dict(lw=0.5), capprops=dict(lw=0))
    for p, v in zip(bp["boxes"], vv): p.set_facecolor(RC[v]); p.set_edgecolor(INK2)
    ax.set_xticks(range(1, 6)); ax.set_xticklabels(["250 m", "500 m", "2 km", "Gauss.", "Exp."]); ax.set_ylabel("Rank correlation with the 1-km buffer"); ax.set_ylim(0.4, 1.0); tag(ax, "f", "Block tree exposure, by city")
    for a in AX[0]: a.set_xlabel("HOLC grade")
    for a in AX[1]: a.set_xlabel("Buffer")
    fig.tight_layout(w_pad=1.6, h_pad=2.0); save(fig, "fig37_a_buffer_sensitivity")

    # edge effect figure
    fig, ax = plt.subplots(1, 3, figsize=(W2, 60 * MM))
    k = ["r250", "r500", "r1000", "r2000"]; H = json.load(open(TB + "exposure_headline.json"))
    y = [100 * H["edge"][v]["pop_share_lt99"] for v in k]; ax[0].bar(range(4), y, 0.62, color=[RC[v] for v in k], **EDGE)
    for i, v in enumerate(y): ax[0].text(i, v + 0.6, f"{v:.0f}%", ha="center", va="bottom", fontsize=6)
    ax[0].set_xticks(range(4)); ax[0].set_xticklabels(["250 m", "500 m", "1 km", "2 km"]); ax[0].set_ylabel("Residents whose buffer extends\nbeyond the mapped area (%)"); ax[0].set_ylim(0, max(y) * 1.18); ax[0].set_xlabel("Buffer radius"); tag(ax[0], "a")
    vs = ["r1000", "r1000_fullcov", "r1000_trunc", "r1000_pointgrade"]; vl = ["All blocks\n(mapped part\nof buffer)", "Blocks with a\nfully mapped\nbuffer", "Unmapped part\ncounted as\nno vegetation", "Grade from\nblock interior\npoint"]
    for c in ("tree", "shrub", "grass"):
        x = np.arange(4) + off[c]; yy = np.array([S.loc[(c, v), "d_over_a"] for v in vs]); lo = np.array([S.loc[(c, v), "d_over_a_lo"] for v in vs]); hi = np.array([S.loc[(c, v), "d_over_a_hi"] for v in vs])
        ax[1].errorbar(x, yy, yerr=[yy - lo, hi - yy], fmt="o", ms=4, mfc=CC[c], mec=DC[c], mew=0.6, ecolor=DC[c], elinewidth=0.7, label={"tree": "Trees", "shrub": "Shrubs", "grass": "Grass"}[c])
    ax[1].axhline(1, color=INK, lw=0.5, ls=(0, (3, 2))); ax[1].set_xticks(range(4)); ax[1].set_xticklabels(vl, fontsize=5.5); ax[1].set_ylabel("Exposure in grade D relative to grade A"); ax[1].set_ylim(0.35, 1.1)
    ax[1].legend(loc="lower right", ncol=3); tag(ax[1], "b", "1-km buffer, edge treatments")
    a_ = R[(R.cls == "tree") & (R.variant == "r1000")].set_index("city"); b_ = R[(R.cls == "tree") & (R.variant == "r1000_fullcov")].set_index("city"); d = pd.concat([(a_.A - a_.D).rename("x"), (b_.A - b_.D).rename("y")], axis=1).dropna()
    ax[2].scatter(d.x, d.y, s=9, facecolor=C_TREE, edgecolor=D_TREE, linewidth=0.4, alpha=0.9); lim = [min(d.min()) - 2, max(d.max()) + 2]; ax[2].plot(lim, lim, color=INK, lw=0.5, ls=(0, (3, 2)))
    ax[2].set_xlim(lim); ax[2].set_ylim(lim); ax[2].set_aspect("equal"); ax[2].set_xlabel("A minus D tree exposure, all blocks (points)"); ax[2].set_ylabel("A minus D, blocks with fully mapped buffer")
    ax[2].text(0.05, 0.95, f"r = {np.corrcoef(d.x, d.y)[0, 1]:.2f}\nn = {len(d)} cities", transform=ax[2].transAxes, va="top", fontsize=6); tag(ax[2], "c")
    save(fig, "fig37_b_edge_effect")

# ================================================================= acquisition dates (3.1, 1.7)
if "dates" in which:
    T = pd.read_csv(TB + "city_naip_dates.csv"); S = pd.read_csv(TB + "dates_sensitivity.csv"); H = json.load(open(TB + "dates_headline.json")); Gd = pd.read_csv(TB + "dates_city_grade.csv")
    fig = plt.figure(figsize=(W2, 122 * MM)); gs = fig.add_gridspec(2, 12)
    ax = fig.add_subplot(gs[0, 0:3]); yc = H["main_year_counts"]; ys = sorted(yc); YC = {"2019": "#d9d9d9", "2020": "#bdbdbd", "2021": "#90C5BF", "2022": "#4f9a92", "2023": "#236b64"}
    ax.bar(range(len(ys)), [yc[y] for y in ys], 0.66, color=[YC[y] for y in ys], **EDGE)
    for i, y in enumerate(ys): ax.text(i, yc[y] + 1.5, str(yc[y]), ha="center", va="bottom", fontsize=6)
    ax.set_xticks(range(len(ys))); ax.set_xticklabels(ys); ax.set_ylabel("Number of cities"); ax.set_xlabel("Year of NAIP imagery"); ax.set_ylim(0, max(yc.values()) * 1.15); tag(ax, "a")
    ax = fig.add_subplot(gs[0, 3:7]); m = H["month_area_share"]; mm = [100 * m[str(k)] for k in range(1, 13)]
    ax.bar(range(1, 13), mm, 0.72, color=["#81BF3B" if 5 <= k <= 9 else "#d9d9d9" for k in range(1, 13)], **EDGE)
    ax.set_xticks(range(1, 13)); ax.set_xticklabels(list("JFMAMJJASOND")); ax.set_ylabel("Share of mapped area (%)"); ax.set_xlabel("Month of NAIP acquisition")
    ax.legend(handles=[Patch(facecolor="#81BF3B", label="May–September", **EDGE), Patch(facecolor="#d9d9d9", label="Other months", **EDGE)], loc="upper left"); ax.set_ylim(0, max(mm) * 1.3); tag(ax, "b")
    # c: tree canopy cover by grade 2019-2023 (NLCD TCC) -- stability over the period of the imagery
    ax = fig.add_subplot(gs[0, 7:12]); yrs = [2019, 2020, 2021, 2022, 2023]
    for g in G:
        y = [S[(S.subset == f"NLCD tree canopy cover {yy}")][f"mean_{g}"].iloc[0] for yy in yrs]; ax.plot(yrs, y, color=GRADE[g], marker="o", ms=3.5, mec=INK2, mew=0.4, lw=1.2, label=f"Grade {g}")
        ax.text(2023.12, y[-1], f"{g}", va="center", fontsize=6)
    ax.set_xticks(yrs); ax.set_xlim(2018.7, 2023.5); ax.set_ylim(10, 36); ax.set_ylabel("NLCD tree canopy cover (%)"); ax.set_xlabel("Year"); tag(ax, "c", "Annual canopy cover by HOLC grade, 2019–2023")
    # d: D/A ratio for subsets
    ax = fig.add_subplot(gs[1, 0:9])
    subs = [("all cities", "All 212\ncities"), ("imagery 2021", "2021\nimagery\n(98 cities)"), ("imagery 2022", "2022\nimagery\n(85 cities)"), ("imagery 2023", "2023\nimagery\n(22 cities)"),
            ("imagery 2021-2023 only", "Without\n2019–2020\n(205 cities)"), ("cities with >=90% of area imaged May-Sep", "Cities imaged\nMay–Sep\n(129 cities)"), ("pixels imaged May-Sep only", "Areas imaged\nMay–Sep\nonly"), ("pixels imaged Jun-Aug only", "Areas imaged\nJun–Aug\nonly")]
    off = {"tree": -0.22, "shrub": 0.0, "grass": 0.22}
    for c in ("tree", "shrub", "grass"):
        q = [S[(S.subset == s) & (S.cls == c)].iloc[0] for s, _ in subs]; y = np.array([r.d_over_a for r in q]); lo = np.array([r.d_over_a_lo for r in q]); hi = np.array([r.d_over_a_hi for r in q])
        ax.errorbar(np.arange(len(subs)) + off[c], y, yerr=[y - lo, hi - y], fmt="o", ms=4, mfc=CC[c], mec=DC[c], mew=0.6, ecolor=DC[c], elinewidth=0.7, label={"tree": "Trees", "shrub": "Shrubs", "grass": "Grass"}[c])
    ax.axhline(1, color=INK, lw=0.5, ls=(0, (3, 2))); ax.set_xticks(range(len(subs))); ax.set_xticklabels([l for _, l in subs]); ax.set_ylabel("Cover in grade D relative to grade A"); ax.set_ylim(0.25, 1.5)
    ax.legend(loc="upper left", ncol=3); tag(ax, "d", "HOLC gradient for subsets of cities and acquisition dates (95% CI)")
    # e: change in canopy cover 2019-2023 per city
    ax = fig.add_subplot(gs[1, 9:12]); Y = pd.read_csv(TB + "tcc_by_year_city.csv"); d = Y.tcc_2023 - Y.tcc_2019
    ax.hist(d, bins=np.arange(-3, 3.01, 0.25), color="#90C5BF", **EDGE); ax.axvline(0, color=INK, lw=0.5, ls=(0, (3, 2)))
    ax.set_xlabel("Change in canopy cover,\n2019 to 2023 (points)"); ax.set_ylabel("Number of cities"); tag(ax, "e")
    ax.set_title(f"median absolute change {d.abs().median():.2f}", fontsize=6, loc="right", pad=2)
    save(fig, "fig31_a_dates")

# ================================================================= misclassification (3.6)
if "misc" in which:
    S = pd.read_csv(TB + "enviroatlas_holc.csv"); EA = pd.read_csv(TB + "enviroatlas_city_grade.csv"); SW = pd.read_csv(TB + "misclassification_sweep.csv"); H = json.load(open(TB + "type_headline.json"))
    H24 = pd.read_csv(E24 + "out/tables/table_holc_by_product.csv").set_index("product"); s = S.set_index(["cls", "source"])
    fig, axs = plt.subplots(2, 3, figsize=(W2, 122 * MM)); ax = axs[0, 0]
    items = [("This study, tree", H24.loc["tree"], D_TREE, "-", C_TREE), ("This study, tree + shrub", H24.loc["woody"], "#8a8c2e", "-", "#B8BA4E"), ("Canopy height ≥ 3 m (Meta)", H24.loc["meta3"], "#5B7DB1", (0, (3, 1.5)), "white"), ("NLCD tree canopy cover", H24.loc["tcc"], "#d2596a", (0, (3, 1.5)), "white")]
    for lab, r, col, ls, mf in items:
        ax.plot(range(4), [r[f"mean_{g}"] for g in G], color=col, ls=ls, marker="o", ms=3.6, mfc=mf, mec=col, mew=0.7, lw=1.2, label=f"{lab} ({r.d_over_a:.2f})")
    ax.set_xticks(range(4)); ax.set_xticklabels(G); ax.set_xlabel("HOLC grade"); ax.set_ylabel("Cover (%)"); ax.set_ylim(0, 62); ax.legend(loc="upper right", labelspacing=0.3, title="Definition (grade D relative to A)"); tag(ax, "a", "Other definitions of tree cover, 212 cities")
    ax = axs[0, 1]
    for c, col, dcol, lab in (("woody", C_TREE, D_TREE, "Tree + shrub"), ("low", C_GRASS, D_GRASS, "Shrub + grass")):
        ax.plot(range(4), [s.loc[(c, "ours"), f"mean_{g}"] for g in G], color=dcol, marker="o", ms=3.8, mfc=col, mec=dcol, mew=0.6, lw=1.2, label=f"{lab}, this study")
        ax.plot(range(4), [s.loc[(c, "ea"), f"mean_{g}"] for g in G], color=dcol, marker="s", ms=3.6, mfc="white", mec=dcol, mew=0.7, lw=1.0, ls=(0, (3, 1.5)), label=f"{lab}, EnviroAtlas")
    ax.set_xticks(range(4)); ax.set_xticklabels(G); ax.set_xlabel("HOLC grade"); ax.set_ylabel("Cover (%)"); ax.set_ylim(0, 72); ax.legend(loc="upper right", labelspacing=0.3); tag(ax, "b", "Independent 1-m reference, 44 cities")
    ax = axs[0, 2]; wo = EA.pivot(index="city", columns="grade", values="ours_woody"); we = EA.pivot(index="city", columns="grade", values="ea_woody"); d = pd.concat([(wo.A - wo.D).rename("o"), (we.A - we.D).rename("e")], axis=1).dropna()
    ax.scatter(d.e, d.o, s=11, facecolor=C_TREE, edgecolor=D_TREE, linewidth=0.4); lim = [min(d.min()) - 3, max(d.max()) + 3]; ax.plot(lim, lim, color=INK, lw=0.5, ls=(0, (3, 2))); ax.axhline(0, color=INK2, lw=0.3); ax.axvline(0, color=INK2, lw=0.3)
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_box_aspect(1); ax.set_xlabel("Grade A minus grade D, EnviroAtlas (points)"); ax.set_ylabel("Grade A minus grade D, this study (points)"); tag(ax, "c", "Tree + shrub cover, by city")
    ax.text(0.05, 0.95, f"r = {np.corrcoef(d.o, d.e)[0, 1]:.2f}\nn = {len(d)} cities", transform=ax.transAxes, va="top", fontsize=6)
    # d: difference from the reference by grade
    ax = axs[1, 0]; w = 0.36
    for i, (c, col, dcol, lab) in enumerate((("woody", C_TREE, D_TREE, "Tree + shrub"), ("low", C_GRASS, D_GRASS, "Shrub + grass"))):
        y = [s.loc[(c, "ours minus ea"), f"mean_{g}"] for g in G]; ax.bar(np.arange(4) + (i - 0.5) * w, y, w * 0.94, color=col, label=lab, **EDGE)
        for xi, v in enumerate(y): ax.text(xi + (i - 0.5) * w, v - 0.25, f"{v:.1f}", ha="center", va="top", fontsize=6)
    ax.axhline(0, color=INK, lw=0.5); ax.set_xticks(range(4)); ax.set_xticklabels(G); ax.set_xlabel("HOLC grade"); ax.set_ylabel("This study minus EnviroAtlas (points)"); ax.set_ylim(-9.5, 1.5); ax.legend(loc="upper right", ncol=2); tag(ax, "d", "Difference from the reference by grade")
    # e, f: confusion sweeps (line = symmetric confusion, band = all asymmetric combinations up to that rate)
    def sweep(ax, pair, cols):
        q = SW[SW.pair == pair]; xs = sorted(q.p.unique())
        for col, c, lab in cols:
            lo = [q[(q.p <= x) & (q.q <= x)][col].min() for x in xs]; hi = [q[(q.p <= x) & (q.q <= x)][col].max() for x in xs]; mid = [q[(q.p == x) & (q.q == x)][col].iloc[0] for x in xs]
            ax.fill_between(100 * np.array(xs), lo, hi, color=CC[c], alpha=0.45, lw=0); ax.plot(100 * np.array(xs), mid, color=DC[c], marker="o", ms=3.2, mfc=CC[c], mec=DC[c], mew=0.6, lw=1.1, label=lab)
        ax.axhline(1, color=INK, lw=0.5, ls=(0, (3, 2))); ax.set_ylim(0.35, 1.1); ax.set_xlim(-2, 52); ax.set_ylabel("Cover in grade D relative to grade A"); ax.legend(loc="upper left", ncol=2)
    sweep(axs[1, 1], "tree-shrub", (("tree_d_over_a", "tree", "Trees"), ("shrub_d_over_a", "shrub", "Shrubs"))); axs[1, 1].set_xlabel("Share of each type that belongs to the other (%)"); tag(axs[1, 1], "e", "Confusion between trees and shrubs")
    sweep(axs[1, 2], "shrub-grass", (("shrub_d_over_a", "shrub", "Shrubs"), ("grass_d_over_a", "grass", "Grass"))); axs[1, 2].set_xlabel("Share of each type that belongs to the other (%)"); tag(axs[1, 2], "f", "Confusion between shrubs and grass")
    save(fig, "fig36_a_misclassification")

# ================================================================= other products (3.2)
if "prod" in which:
    T = pd.read_csv(E24 + "out/tables/table_agreement.csv"); Hh = pd.read_csv(E24 + "out/tables/table_holc_by_product.csv").set_index("product"); J = json.load(open(E24 + "out/tables/headline.json"))
    SC = pd.read_csv(E15 + "out/tables/table_scale_effect.csv")
    fig = plt.figure(figsize=(W2, 128 * MM)); sf = fig.subfigures(2, 1); top = sf[0].subplots(1, 2, width_ratios=[1, 2.1]); bot4 = sf[1].subplots(1, 4, width_ratios=[1.2, 1, 1, 1])
    # a: cover by class and product
    ax = top[0]; prods = [("This study\n(0.6 m)", "tree", "shrub", "grass", "ours"), ("GLC_FCS10\n(10 m)", "glc_tree", "glc_shrub", "glc_grass", "p"), ("WorldCover\n(10 m)", "wc_tree", "wc_shrub", "wc_grass", "p")]
    t = T.set_index(["product", "ours"]); val = {}
    for lab, a, b, c, kind in prods:
        if kind == "ours": val[lab] = [t.loc[("glc_tree", "tree"), "mean_ours"], t.loc[("glc_shrub", "shrub"), "mean_ours"], t.loc[("glc_grass", "grass"), "mean_ours"]]
        else: val[lab] = [t.loc[(a, "tree"), "mean_product"], t.loc[(b, "shrub"), "mean_product"], t.loc[(c, "grass"), "mean_product"]]
    x = np.arange(3); bot = np.zeros(3)
    for i, (c, lab) in enumerate((("tree", "Tree"), ("shrub", "Shrub"), ("grass", "Grass"))):
        y = np.array([val[p[0]][i] for p in prods]); ax.bar(x, y, 0.6, bottom=bot, color=CC[c], label=lab, **EDGE)
        for xi, (yi, bi) in enumerate(zip(y, bot)):
            if yi > 2.2: ax.text(xi, bi + yi / 2, f"{yi:.1f}", ha="center", va="center", fontsize=6)
        bot += y
    for xi, b in enumerate(bot): ax.text(xi, b + 0.8, f"{b:.1f}", ha="center", va="bottom", fontsize=6, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels([p[0] for p in prods]); ax.set_ylabel("Share of the 212 city cores (%)"); ax.set_ylim(0, 60); ax.legend(loc="upper left", ncol=3); tag(ax, "a", "Mapped cover by type")
    # b: what the 10-m labels call the area we map as each type
    ax = top[1]; g = J["glc_xt"]["of_our_class_pct_by_glc"]; cats = [("tree", "Tree", C_TREE), ("shrub", "Shrub", C_SHRUB), ("grass", "Grass", C_GRASS), ("cropland", "Cropland", "#C9A27A"), ("wetland", "Wetland", "#9AD1C9"), ("impervious", "Impervious surface", "#bdbdbd"), ("water", "Water / other", "#9CC3E6")]
    rows = [("tree", "Tree"), ("shrub", "Shrub"), ("grass", "Grass"), ("non", "Not vegetation")]; left = np.zeros(4)
    for k, lab, col in cats:
        v = np.array([g[r][k] + (g[r]["other"] if k == "water" else 0) for r, _ in rows]); ax.barh(range(4), v, 0.62, left=left, color=col, label=lab, **EDGE)
        for yi, (vi, li) in enumerate(zip(v, left)):
            if vi >= 6: ax.text(li + vi / 2, yi, f"{vi:.0f}", ha="center", va="center", fontsize=6)
        left += v
    ax.set_yticks(range(4)); ax.set_yticklabels([f"{l}\n(this study)" for _, l in rows]); ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel("Share of the area by GLC_FCS10 class at 10 m (%)")
    ax.set_ylim(3.55, -1.25); ax.legend(loc="upper center", ncol=4, columnspacing=1.0, handletextpad=0.4); tag(ax, "b", "GLC_FCS10 class (10 m) of the area mapped as each type in this study")
    # c: correlation at 30 m
    ax = bot4[0]; w = 0.36
    r1 = [t.loc[("glc_tree", "tree"), "r_pixel"], t.loc[("glc_shrub", "shrub"), "r_pixel"], t.loc[("glc_grass", "grass"), "r_pixel"]]; r2 = [t.loc[("wc_tree", "tree"), "r_pixel"], t.loc[("wc_shrub", "shrub"), "r_pixel"], t.loc[("wc_grass", "grass"), "r_pixel"]]
    ax.bar(np.arange(3) - w / 2, r1, w * 0.94, color=[C_TREE, C_SHRUB, C_GRASS], **EDGE); ax.bar(np.arange(3) + w / 2, r2, w * 0.94, color=[C_TREE, C_SHRUB, C_GRASS], hatch="////", edgecolor=INK2, linewidth=0.3)
    for i, (a_, b_) in enumerate(zip(r1, r2)):
        ax.text(i - w / 2, max(a_, 0) + 0.015, f"{a_:.2f}", ha="center", va="bottom", fontsize=6); ax.text(i + w / 2, max(b_, 0) + 0.015, f"{b_:.2f}", ha="center", va="bottom", fontsize=6)
    ax.axhline(0, color=INK, lw=0.5); ax.set_xticks(range(3)); ax.set_xticklabels(["Tree", "Shrub", "Grass"]); ax.set_ylabel("Correlation with this study\n(30-m cover fractions)"); ax.set_ylim(-0.12, 1.12)
    ax.legend(handles=[Patch(facecolor="white", label="GLC_FCS10", **EDGE), Patch(facecolor="white", hatch="////", label="WorldCover", edgecolor=INK2, linewidth=0.3)], loc="upper right"); tag(ax, "c")
    # d-f: HOLC gradient by product
    for j, (c, ttl, keys) in enumerate((("tree", "Tree", ("tree", "glc_tree", "wc_tree")), ("shrub", "Shrub", ("shrub", "glc_shrub", "wc_shrub")), ("grass", "Grass", ("grass", "glc_grass", "wc_grass")))):
        ax = bot4[j + 1]
        for k, ls, mk, lab in zip(keys, ("-", (0, (3, 1.5)), (0, (1, 1.2))), ("o", "s", "^"), ("This study", "GLC_FCS10", "WorldCover")):
            ax.plot(range(4), [Hh.loc[k, f"mean_{g}"] for g in G], color=DC[c], ls=ls, marker=mk, ms=3.6, mfc=CC[c] if k == c else "white", mec=DC[c], mew=0.6, lw=1.1, label=lab)
        ax.set_xticks(range(4)); ax.set_xticklabels(G); ax.set_xlabel("HOLC grade"); ax.set_ylabel(f"{ttl} cover (%)"); ax.set_ylim(0, None); tag(ax, "def"[j], ttl)
        if j == 0: ax.legend(loc="upper right", labelspacing=0.3)
    save(fig, "fig32_b_products")
