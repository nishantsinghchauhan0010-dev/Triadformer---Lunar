"""v2 results against the rule in SUCCESS_RULE.md.   python compare_v2.py --data DIR --runs DIR --out DIR"""
import argparse, csv, json
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
from scipy.stats import t as T
from sklearn.metrics import adjusted_rand_score as ARI
from analyze import stability, probe, eta2, band_params, K0
ap = argparse.ArgumentParser(); [ap.add_argument("--"+k, required=True) for k in ("data", "runs", "out")]; a = ap.parse_args()
tab = {k: np.array(v, float) for k, v in zip(*(lambda q: (q[0], zip(*q[1:])))(list(csv.reader(open(Path(a.data)/"patch_table.csv")))))}
sp = np.load(Path(a.data)/"patch_spectra.npz"); V = dict(band_params(sp["mean"], sp["wl"]), feo=tab["feo"], elev=tab["elev"])
R = {f.stem: json.loads(f.read_text()) for f in sorted(Path(a.runs).glob("v2*__s?.json"))}; assert R and not any(r["smoke"] for r in R.values())
def one(t):
    Z = np.load(Path(a.runs)/(t+".npz")); z, k = Z["z"].astype(float), Z["keep"]; s, L = stability(z, K0, 20); l = L[s["medoid"]]
    r = R[t]; o = r["ref"]["patch_mean"]
    return t, l, dict(sil=s["sil"], db=s["db"], ch=s["ch"], ari=s["ari"], mse=r["val"]["mse"], sam=r["val"]["sam_refl"], gate=float(r["val"]["mse"] < o["mse"] and r["val"]["sam_refl"] < o["sam_refl"]),
        **{"R2_"+q: probe(z, V[q][k], tab["row"][k]) for q in ("bd1", "bd2", "r1500", "feo", "elev")}, **{"eta_"+q: eta2(V[q][k], l) for q in ("r1500", "bd1", "feo", "elev")})
G = {}
for t, l, m in Parallel(n_jobs=-2)(delayed(one)(t) for t in R): G.setdefault(R[t]["cfg"]["name"], {})[R[t]["cfg"]["seed"]] = (l, m)
for g in G.values():                                # agreement of each seed's partition with those of the other seeds
    for s in g: g[s][1]["seed_ari"] = float(np.mean([ARI(g[s][0], g[q][0]) for q in g if q != s])) if len(g) > 1 else float("nan")
ks = list(next(iter(next(iter(G.values())).values()))[1]); out = {n: {k: [g[s][1][k] for s in sorted(g)] for k in ks} for n, g in G.items()}
def diff(x, y, k):
    d = np.array(out[x][k])-np.array(out[y][k]); h = T.ppf(.975, len(d)-1)*d.std(ddof=1)/np.sqrt(len(d)); return dict(mean=float(d.mean()), lo=float(d.mean()-h), hi=float(d.mean()+h))
cols = ("sil", "db", "ch", "ari", "seed_ari", "mse", "sam", "gate", "R2_bd1", "R2_bd2", "R2_r1500", "R2_feo", "R2_elev", "eta_r1500", "eta_feo", "eta_elev"); tests = {}
for nm in ("band", "albedo"):
    print(f"\n== {nm}\n{'model':28s}"+"".join(f"{c:>15s}" for c in cols))
    for n in sorted(out, key=lambda n: ("shuf" in n, n)):
        if f"-{nm}" in n: print(f"{n:28s}"+"".join(f"{np.mean(out[n][c]):8.4f}±{np.std(out[n][c], ddof=1):.4f}" if c != "ch" else f"{np.mean(out[n][c]):9.0f}±{np.std(out[n][c], ddof=1):4.0f} " for c in cols)+f"  n={len(out[n]['sil'])}")
    for x, y in (("triad_s", "late_matched_s"), ("triad_s", "uni2d"), ("triad", "late_matched"), ("triad", "uni2d"), ("triad_res", "uni2d"), ("triad_s", "triad_s-shuf")):
        for k in ("R2_bd1", "R2_bd2", "seed_ari", "R2_feo", "R2_elev", "mse", "sam", "sil", "db"):
            q = f"{y.split('-')[0]}-{nm}-shuf_demfeo" if "shuf" in y else f"{y}-{nm}"; d = diff(f"{x}-{nm}", q, k); tests[f"{x}-{nm} minus {q}: {k}"] = d
            print(f"  {x:10s} - {q:30s} {k:9s} {d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}] {'*' if d['lo'] > 0 or d['hi'] < 0 else ''}")
Path(a.out).mkdir(parents=True, exist_ok=True); (Path(a.out)/"v2_numbers.json").write_text(json.dumps(dict(runs=out, tests=tests), indent=1))
