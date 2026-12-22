"""All clustering, statistics, tables and figures from the finished runs. CPU only, no training.
python analyze.py --data ../data --runs ../results/runs --out ../results/analysis
Writes numbers.json (single source of every reported value). make_paper.py turns it into LaTeX.
"""
import argparse, csv, json, warnings
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
from scipy.stats import wilcoxon, rankdata, norm
from sklearn.cluster import KMeans
from sklearn.linear_model import RidgeCV
from sklearn.metrics import (silhouette_score as SIL, davies_bouldin_score as DBI, calinski_harabasz_score as CHI,
                             adjusted_rand_score as ARI, normalized_mutual_info_score as NMI)
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")
MAIN = ["uni2d", "uni3d", "early", "late", "late_matched", "triad", "triad_res"]
KS, K0, NI, NB = range(4, 16), 10, 20, 100
pick = lambda x: dict(sil=float(x[0]), db=float(x[1]), ch=float(x[2]))


def km(z, k, s, ni=10): return KMeans(k, n_init=ni, random_state=s).fit_predict(z)
def idx(z, l): return np.array([SIL(z, l), DBI(z, l), CHI(z, l)])


def stability(z, k, n=NI):
    """n independent initialisations: mean indices, pairwise NMI/ARI, and the medoid (most representative) partition."""
    L = [km(z, k, s) for s in range(n)]; A = np.eye(n); nm = []
    for i in range(n):
        for j in range(i): A[i, j] = A[j, i] = ARI(L[i], L[j]); nm.append(NMI(L[i], L[j]))
    m = int(A.sum(1).argmax()); V = np.array([idx(z, l) for l in L]); t = A[np.tril_indices(n, -1)]
    return dict(sil=V[:, 0].mean(), sil_sd=V[:, 0].std(), db=V[:, 1].mean(), db_sd=V[:, 1].std(), ch=V[:, 2].mean(), ch_sd=V[:, 2].std(),
                nmi=np.mean(nm), nmi_sd=np.std(nm), ari=t.mean(), ari_sd=t.std(), min_size=float(np.mean([np.bincount(l).min() for l in L])),
                medoid=m, medoid_idx=pick(V[m])), L


def eta2(v, l):
    ok = np.isfinite(v); v, l = v[ok], l[ok]; g = v.mean()
    return float(sum((l == c).sum()*(v[l == c].mean()-g)**2 for c in np.unique(l))/((v-g)**2).sum())


def cramer(a, b):
    T = np.array([[((a == i) & (b == j)).sum() for j in np.unique(b)] for i in np.unique(a)], float); n = T.sum()
    E = T.sum(1, keepdims=True)*T.sum(0, keepdims=True)/n; return float(np.sqrt(((T-E)**2/E).sum()/(n*(min(T.shape)-1))))


def probe(z, y, rows):
    """R2 of a ridge read-out of y from the latent vector, predicted on held-out contiguous row blocks with a one-row buffer."""
    p = np.full(len(y), np.nan)
    for b in np.array_split(np.unique(rows), 5):
        te = (rows >= b[0]) & (rows <= b[-1]); tr = (rows < b[0]-1) | (rows > b[-1]+1)
        s = StandardScaler().fit(z[tr]); p[te] = RidgeCV(np.logspace(-2, 4, 13)).fit(s.transform(z[tr]), y[tr]).predict(s.transform(z[te]))
    return float(1-((y-p)**2).sum()/((y-y.mean())**2).sum())


def draws(n, rows, scheme, r):
    g = np.random.default_rng(10_000+r); k = int(.8*n)
    if scheme == "subsample": return g.choice(n, k, replace=False)
    if scheme == "bootstrap": return g.choice(n, k, replace=True)
    u = np.unique(rows); B = 5                      # moving blocks of five patch rows, drawn with replacement
    st = g.integers(0, len(u)-B+1, int(np.ceil(k/(3*B)))); return np.concatenate([np.where((rows >= u[s]) & (rows < u[s]+B))[0] for s in st])


def one_draw(Z, rows, scheme, r):
    i = draws(len(rows), rows, scheme, r); return [idx(z[i], km(z[i], K0, r, 5)) for z in Z]


def paired(a, b):
    d = a-b; nz = d[d != 0]; rk = rankdata(np.abs(nz)); tot = rk.sum()
    return dict(mean=float(d.mean()), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)), T=float(min(rk[nz > 0].sum(), rk[nz < 0].sum())),
                p=float(wilcoxon(a, b).pvalue), rrb=float((rk[nz > 0].sum()-rk[nz < 0].sum())/tot), frac=float((d > 0).mean()))


def holm(ps):
    o = np.argsort(ps); out = np.empty(len(ps)); m = 0
    for k, i in enumerate(o): m = max(m, min(1, (len(ps)-k)*ps[i])); out[i] = m
    return out


def band_params(mean, wl):
    """Continuum-removed band parameters on destriped reflectance (relative values; see Sec. 3.2)."""
    at = lambda w, h=25: mean[:, np.abs(wl-w) <= h].mean(1)
    def depth(l, r, a, b):
        s = (wl >= a) & (wl <= b); c = at(l)[:, None]+(at(r)-at(l))[:, None]*(wl[s]-l)/(r-l); q = mean[:, s]/c
        q = np.stack([np.convolve(np.pad(x, 2, "edge"), np.ones(5)/5, "valid") for x in q]); return 1-q.min(1), wl[s][q.argmin(1)]
    b1, c1 = depth(830, 1250, 850, 1200); b2, c2 = depth(1600, 2450, 1700, 2400)
    return dict(bd1=b1, bc1=c1, bd2=b2, bc2=c2, r1500=at(1500))


def main():
    ap = argparse.ArgumentParser()
    for k in ("data", "runs", "out"): ap.add_argument("--"+k, required=True)
    ap.add_argument("--quick", action="store_true"); a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    R = {f.stem: json.loads(f.read_text()) for f in sorted(Path(a.runs).glob("*__s?.json"))}
    assert R, "no runs found"; smoke = any(r["smoke"] for r in R.values())
    ni, nb = (4, 12) if a.quick else (NI, NB)
    Zs = {t: np.load(Path(a.runs)/(t+".npz")) for t in R}; z = {t: Zs[t]["z"].astype(np.float64) for t in R}
    tab = {k: np.array(v, float) for k, v in zip(*(lambda q: (q[0], zip(*q[1:])))(list(csv.reader(open(Path(a.data)/"patch_table.csv")))))}
    sp = np.load(Path(a.data)/"patch_spectra.npz"); phys = band_params(sp["mean"], sp["wl"])
    V = {"feo": tab["feo"], "elev": tab["elev"], "slope": tab["slope"], "missing": 1-tab["dem_valid"], "bd2": phys["bd2"], "bd1": phys["bd1"], "r1500": phys["r1500"]}
    par = Parallel(n_jobs=-2)
    N = dict(smoke=smoke, n_runs=len(R), device=sorted({r["device"] for r in R.values()}), train_minutes=sum(r["seconds"] for r in R.values())/60)

    st = dict(zip(R, par(delayed(stability)(z[t], K0, ni) for t in R))); per = {}
    for t, r in R.items():
        kp = Zs[t]["keep"]; s, L = st[t]; l = L[s["medoid"]]; e = {k: eta2(v[kp], l) for k, v in V.items() if np.nanstd(v[kp]) > 0}
        com = np.isin(kp, np.where(tab["kept"] == 1)[0]); q = {}
        if not com.all():                           # ladder steps trained on 261 patches: also score the 201 common patches
            q["common"] = stability(z[t][com], K0, ni)[0]
        per[t] = dict(s, eta2=e, cramer_col=cramer(l, tab["col"][kp]), cramer_fill=cramer(l, (tab["dem_valid"][kp] < .999).astype(int)) if np.ptp((tab["dem_valid"][kp] < .999).astype(int)) else 0.0,
                      probe={k: probe(z[t], V[k][kp], tab["row"][kp]) for k in ("bd1", "bd2", "r1500", "feo", "elev") if np.isfinite(V[k][kp]).all()},
                      val=r["val"], train=r["train"], ref=r["ref"], params=r["params"], macs=r["macs"], **q)
        if "att" in Zs[t] and Zs[t]["att"].ndim == 3 and Zs[t]["att"].shape[2] == 2:
            w = Zs[t]["att"][:, :, 0]; per[t]["att"] = dict(dem_mean=w.mean(0).tolist(), dem_sd=w.std(0).tolist())
    N["runs"] = per; g = {}
    def flat(d, p=""):
        for k, v in d.items():
            if isinstance(v, dict): yield from flat(v, p+k+".")
            elif isinstance(v, (int, float, np.floating)): yield p+k, float(v)
    for t, r in R.items(): g.setdefault(f"{r['cfg']['stage']}/{r['cfg']['name']}", []).append(dict(flat(per[t])))
    N["agg"] = {k: {m: [float(np.mean([x[m] for x in v])), float(np.std([x[m] for x in v], ddof=1)) if len(v) > 1 else 0.0, len(v)] for m in v[0] if all(m in x for x in v)} for k, v in g.items()}

    have = [m for m in MAIN if f"main__{m}__s0" in R]
    # do the units and their FeO association survive the input corrections? (TriadFormer, 201 common patches)
    cm = np.where(tab["kept"] == 1)[0]
    lab = lambda t: (lambda kp: st[t][1][st[t][0]["medoid"]][np.isin(kp, cm)])(Zs[t]["keep"])
    fin = [lab(t) for t in R if t.startswith("main__triad__s")]
    if fin:
        N["agree"] = {"final": dict(ari=float(np.mean([ARI(x, y) for i, x in enumerate(fin) for y in fin[:i]])) if len(fin) > 1 else None, eta_feo=float(np.mean([eta2(tab["feo"][cm], x) for x in fin])))}
        for L in ("L0", "L1", "L2", "L3", "L4"):
            u = [lab(t) for t in R if t.startswith(f"ladder__{L}-triad__")]
            if u: N["agree"][L] = dict(ari=float(np.mean([ARI(x, y) for x in u for y in fin])), eta_feo=float(np.mean([eta2(tab["feo"][cm], x) for x in u])))
    # what the attention weights follow, and how similar the partitions of different models are
    from scipy.stats import spearmanr
    A = [(t, h) for t in R if t.startswith("main__triad__s") for h in range(Zs[t]["att"].shape[1])]
    N["att_rho"] = {k: [float(spearmanr(Zs[t]["att"][:, h, 0], V[k][Zs[t]["keep"]])[0]) for t, h in A] for k in ("r1500", "bd1", "feo", "elev")}
    N["cross_ari"] = {m: float(np.mean([ARI(x, lab(t)) for x in fin for t in R if t.startswith(f"main__{m}__s")])) for m in MAIN if m != "triad" and f"main__{m}__s0" in R} if fin else {}
    if have:
        seeds = sorted({int(t[-1]) for t in R if t.startswith("main__")}); keep = Zs["main__triad__s0"]["keep"]; rows = tab["row"][keep]
        jobs = [(m, s, k) for m in have for s in seeds for k in KS]
        sw = par(delayed(lambda m, s, k: stability(z[f"main__{m}__s{s}"], k, ni)[0])(*j) for j in jobs); N["ksweep"] = {}
        for m in have:
            N["ksweep"][m] = {str(k): {q: [float(np.mean(v)), float(np.std(v))] for q in ("sil", "db", "ch", "ari", "nmi", "min_size") for v in [[w[q] for j, w in zip(jobs, sw) if j[0] == m and j[2] == k]]} for k in KS}
        N["krank"] = {str(k): sorted(have, key=lambda m: -N["ksweep"][m][str(k)]["sil"][0]) for k in KS}
        N["resample"], N["tests"] = {}, {}; Z = [z[f"main__{m}__s0"] for m in have]
        for sch in ("subsample", "bootstrap", "block"):
            B = np.array(par(delayed(one_draw)(Z, rows, sch, r) for r in range(nb)))             # replicate x model x index
            N["resample"][sch] = {m: {q: [float(B[:, i, j].mean()), float(B[:, i, j].std()), *map(float, np.percentile(B[:, i, j], [2.5, 97.5]))] for j, q in enumerate(("sil", "db", "ch"))} for i, m in enumerate(have)}
            for ref in ("triad", "triad_res"):
                if ref not in have: continue
                T = {(m, q): paired(B[:, have.index(ref), j], B[:, i, j]) for i, m in enumerate(have) if m != ref for j, q in enumerate(("sil", "db", "ch"))}
                for (k, v), h in zip(T.items(), holm([v["p"] for v in T.values()])): v["holm"] = float(h)
                N["tests"][f"{sch}/{ref}"] = {f"{m}/{q}": v for (m, q), v in T.items()}
        # representative units: medoid partition, matched across initialisations and training seeds
        N["units"] = {}
        for ref in ("triad", "triad_res"):
            if ref not in have: continue
            t = f"main__{ref}__s0"; s, L = st[t]; l = L[s["medoid"]]; f = tab["feo"][keep]
            o = np.argsort([-np.median(f[l == c]) for c in range(K0)]); l = np.argsort(o)[l]; alt = [x for i, x in enumerate(L) if i != s["medoid"]]
            oth = [st[f"main__{ref}__s{q}"] for q in seeds if q]; oth = [x[1][x[0]["medoid"]] for x in oth]
            def match(c, P):
                A = l == c; J = []
                for p in P: b = max(range(p.max()+1), key=lambda j: (A & (p == j)).sum()/(A | (p == j)).sum()); J.append(((A & (p == b)).sum()/(A | (p == b)).sum(), np.median(f[p == b])))
                return np.array(J) if J else np.zeros((1, 2))*np.nan
            U = []
            for c in range(K0):
                i = l == c; J, S_ = match(c, alt), match(c, oth); q = lambda v: [float(x) for x in np.percentile(v[keep][i], [50, 25, 75])]
                U.append(dict(unit=c, n=int(i.sum()), feo=q(V["feo"]), elev=q(V["elev"]), slope=q(V["slope"]), bd1=q(V["bd1"]), bd2=q(V["bd2"]), bc2=q(phys["bc2"]), r1500=q(V["r1500"]),
                              missing=float((1-tab["dem_valid"][keep][i]).mean()), jac_init=float(J[:, 0].mean()), jac_min=float(J[:, 0].min()), feo_init=[float(J[:, 1].min()), float(J[:, 1].max())], jac_train=float(S_[:, 0].mean()), cols=[int((tab["col"][keep][i] == k).sum()) for k in range(3)], lat=[float(tab["lat"][keep][i].min()), float(tab["lat"][keep][i].max())]))
            N["units"][ref] = U; np.savez(out/f"units_{ref}.npz", label=l, keep=keep, row=rows, col=tab["col"][keep], z=z[t])
    (out/"numbers.json").write_text(json.dumps(N, indent=1, default=float)); print("numbers.json:", len(R), "runs", "(SMOKE - not results)" if smoke else "")


if __name__ == "__main__": main()
