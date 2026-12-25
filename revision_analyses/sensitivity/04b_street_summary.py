"""Summary of the street-tree comparison (Supplementary Note 5): leaf phenology and leaf type of the mapped tree class."""
import os, sys; _HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); import config
import glob, os, json
import numpy as np, pandas as pd
EXP = config.WORK
T = {}
for f in sorted(glob.glob(EXP + "out/street/*.npz")):
    inv, city = os.path.basename(f)[:-4].split("__", 1); T.setdefault(city, np.zeros((3, 4, 5, 9, 6, 2), np.int64)); T[city] += np.load(f)["tab"]
# tab axes: phenology (dec, evg, unknown) | leaf (broad, needle, palm, unknown) | DBH bin | class at point (non, EBT, DBT, ENT, DNT, mixed, ES, DS, grass) | majority tree class within 3 m (none, EBT, DBT, ENT, DNT, mixed) | poor condition
ALL = sum(T.values()); H = dict(n_points=int(ALL.sum()), n_cities=len(T), points_by_city={c: int(v.sum()) for c, v in T.items()})


def acc(m):          # m: reference (rows) x prediction (cols)
    m = np.asarray(m, float); rec = np.diag(m) / np.maximum(m.sum(1), 1); prec = np.diag(m) / np.maximum(m.sum(0), 1)
    return dict(n=float(m.sum()), overall=float(np.trace(m) / max(m.sum(), 1)), recall=rec.tolist(), precision=prec.tolist(), balanced=float(rec.mean()), matrix=m.tolist(),
                majority_baseline=float(m.sum(1).max() / max(m.sum(), 1)))


def tables(t, use="maj"):
    x = t.sum(axis=(2, 5))                                             # phen, leaf, ctr, maj
    y = x.sum(2) if use == "maj" else x.sum(3)[:, :, :6]               # phen, leaf, tree class (0 none, 1 EBT, 2 DBT, 3 ENT, 4 DNT, 5 mixed)
    ph = np.array([[y[0, :, [2, 4]].sum(), y[0, :, [1, 3]].sum()], [y[1, :, [2, 4]].sum(), y[1, :, [1, 3]].sum()]])           # ref dec/evg x pred dec/evg
    lf = np.array([[y[:, 0, [1, 2]].sum(), y[:, 0, [3, 4]].sum()], [y[:, 1, [1, 2]].sum(), y[:, 1, [3, 4]].sum()]])           # ref broad/needle x pred broad/needle
    j4 = np.array([[y[p, l, k] for k in (1, 2, 3, 4, 5)] for (p, l) in ((1, 0), (0, 0), (1, 1), (0, 1))])                    # ref EB, DB, EN, DN x pred EBT, DBT, ENT, DNT, mixed
    return ph, lf, j4, y


for use in ("maj", "ctr"):
    ph, lf, j4, y = tables(ALL, use)
    H[use] = dict(phenology=acc(ph), leaf=acc(lf), joint4=dict(matrix=j4.tolist(), overall=float(np.trace(j4[:, :4]) / j4.sum()), n=float(j4.sum()), recall=(np.diag(j4[:, :4]) / np.maximum(j4.sum(1), 1)).tolist(),
                  mixed_share=float(j4[:, 4].sum() / j4.sum())))
H["ref_counts"] = dict(phen=ALL.sum(axis=(1, 2, 3, 4, 5)).tolist(), leaf=ALL.sum(axis=(0, 2, 3, 4, 5)).tolist())
rows = []
for c, t in T.items():
    ph, lf, j4, y = tables(t, "maj"); a, b = acc(ph), acc(lf)
    rows.append(dict(city=c, n=int(t.sum()), n_phen=a["n"], phen_overall=a["overall"], phen_rec_dec=a["recall"][0], phen_rec_evg=a["recall"][1], phen_balanced=a["balanced"],
                     ref_evg_share=float(ph[1].sum() / max(ph.sum(), 1)), n_leaf=b["n"], leaf_overall=b["overall"], leaf_rec_broad=b["recall"][0], leaf_rec_needle=b["recall"][1], ref_needle_share=float(lf[1].sum() / max(lf.sum(), 1)),
                     pred_needle_share=float(lf[:, 1].sum() / max(lf.sum(), 1)), pred_evg_share=float(ph[:, 1].sum() / max(ph.sum(), 1)), mixed_share=float(y[:, :, 5].sum() / max(y[:, :, 1:].sum(), 1))))
R = pd.DataFrame(rows).sort_values("n", ascending=False); R.to_csv(EXP + "out/tables/street_tree_by_city.csv", index=False)
big = R[R.n_phen >= 1000]
H["city"] = dict(n_cities_1000=int(len(big)), phen_overall_median=float(big.phen_overall.median()), phen_overall_q=[float(big.phen_overall.quantile(.25)), float(big.phen_overall.quantile(.75))], phen_balanced_median=float(big.phen_balanced.median()),
                 leaf_overall_median=float(big.leaf_overall.median()), r_evg_share=float(np.corrcoef(big.ref_evg_share, big.pred_evg_share)[0, 1]), r_needle_share=float(np.corrcoef(big.ref_needle_share, big.pred_needle_share)[0, 1]))
json.dump(H, open(EXP + "out/tables/street_headline.json", "w"), indent=1)
pd.set_option("display.width", 250); print(R.round(3).to_string()); print(json.dumps({k: v for k, v in H.items() if k != "points_by_city"}, indent=1))
