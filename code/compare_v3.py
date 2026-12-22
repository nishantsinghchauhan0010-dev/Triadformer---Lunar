"""Confirmation runs (stage v3) against SUCCESS_RULE_V3.md.   python compare_v3.py --data DIR --runs DIR --out DIR"""
import argparse, csv, json
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
from scipy.stats import t as T
from analyze import stability, probe, eta2, band_params, K0
ap = argparse.ArgumentParser(); [ap.add_argument("--"+k, required=True) for k in ("data", "runs", "out")]; ap.add_argument("--partial", action="store_true"); a = ap.parse_args()
q = list(csv.reader(open(Path(a.data)/"patch_table.csv"))); tab = {k: np.array([float(r[i]) for r in q[1:]]) for i, k in enumerate(q[0])}
sp = np.load(Path(a.data)/"patch_spectra.npz"); V = dict(band_params(sp["mean"], sp["wl"]), feo=tab["feo"])
R = {f.stem: json.loads(f.read_text()) for f in sorted(Path(a.runs).glob("v3__*__s*.json"))}
assert a.partial or (len(R) == 180 and not any(r["smoke"] for r in R.values())), len(R)
def one(t):
    Z = np.load(Path(a.runs)/(t+".npz")); z, k = Z["z"].astype(float), Z["keep"]; s, L = stability(z, K0, 20); l = L[s["medoid"]]; r = R[t]
    return t, dict(sil=s["sil"], db=s["db"], ch=s["ch"], ari=s["ari"], sam=r["val"]["sam_refl"], **{"R2_"+q: probe(z, V[q][k], tab["row"][k]) for q in ("bd1", "feo")}, **{"eta_"+q: eta2(V[q][k], l) for q in ("r1500", "feo")})
G = {}
for t, m in Parallel(n_jobs=-2)(delayed(one)(t) for t in R): G.setdefault(R[t]["cfg"]["name"], {})[R[t]["cfg"]["seed"]] = m
out = {n: {k: [g[s][k] for s in sorted(g)] for k in next(iter(g.values()))} for n, g in G.items()}; tests = {}
def diff(x, y, k):
    d = np.array(out[x][k])-np.array(out[y][k]); h = T.ppf(.975, len(d)-1)*d.std(ddof=1)/len(d)**.5 if len(d) > 1 else float("nan"); return dict(mean=float(d.mean()), lo=float(d.mean()-h), hi=float(d.mean()+h), wins=int((d > 0).sum()), n=len(d))
for r in ("300", "65"):
    print(f"\n== {r} epochs"); 
    for n in out:
        if f"-e{r}" in n: print(f"{n:26s}"+"".join(f" {k} {np.mean(v):.4f}±{np.std(v, ddof=1) if len(v) > 1 else 0:.4f}" for k, v in out[n].items()), "n", len(out[n]["sil"]))
    for y in [n for n in out if f"-e{r}" in n and n != f"triad-e{r}"]:
        for k in ("sil", "db"):
            d = tests[f"triad-e{r} minus {y}: {k}"] = diff(f"triad-e{r}", y, k); print(f"  triad - {y:26s} {k:4s} {d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}] higher in {d['wins']}/{d['n']}")
p = tests["triad-e300 minus uni2d-e300: sil"]; print("\nPRIMARY TEST:", "CONFIRMED" if p["lo"] > 0 else "NOT CONFIRMED", p)
Path(a.out).mkdir(parents=True, exist_ok=True); (Path(a.out)/"v3_numbers.json").write_text(json.dumps(dict(runs=out, tests=tests), indent=1))
