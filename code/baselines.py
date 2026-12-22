"""Non-neural baselines scored with exactly the metrics of analyze.py (same 201 patches, K = 10, 20 initialisations,
blocked-row read-out, eta2). No training; runs in seconds.
python baselines.py --data ../data --out ../results/analysis/baselines.json
"""
import argparse, csv, json, warnings
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from analyze import stability, probe, eta2, band_params, K0
warnings.filterwarnings("ignore")


def scale(a): return (a-a.min(0))/(a.max(0)-a.min(0)+1e-9)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    rd = list(csv.reader(open(Path(a.data)/"patch_table.csv"))); T = {k: np.array([float(r[i]) for r in rd[1:]]) for i, k in enumerate(rd[0])}
    sp = np.load(Path(a.data)/"patch_spectra.npz"); wl = sp["wl"]; ph = band_params(sp["mean"], wl); ok = T["kept"] == 1; refl = (wl >= 800) & (wl <= 2500)
    X = sp["mean"][ok][:, refl].astype(float); rows = T["row"][ok]
    V = dict(bd1=ph["bd1"][ok], bd2=ph["bd2"][ok], r1500=ph["r1500"][ok], feo=T["feo"][ok], elev=T["elev"][ok])
    ctx = scale(np.c_[T["feo"][ok], T["elev"][ok]]); alb = X/X.mean(1, keepdims=True)
    sets = {"pca8_raw": PCA(8).fit_transform(scale(X)), "pca8_albedo": PCA(8).fit_transform(scale(alb)),
            "pca8_raw+ctx": np.c_[PCA(8).fit_transform(scale(X)), ctx], "pca8_albedo+ctx": np.c_[PCA(8).fit_transform(scale(alb)), ctx]}
    out = {}
    for k, Z in sets.items():
        s, L = stability(Z, K0, 20); l = L[s["medoid"]]
        out[k] = dict(sil=s["sil"], db=s["db"], ch=s["ch"], ari=s["ari"], eta2={q: eta2(v, l) for q, v in V.items()},
                      probe={q: probe(Z, v, rows) for q, v in V.items()})
        print(f'{k:18s} sil {s["sil"]:.3f} db {s["db"]:.3f} ch {s["ch"]:.0f} ari {s["ari"]:.2f} | eta2 r1500 {out[k]["eta2"]["r1500"]:.2f} feo {out[k]["eta2"]["feo"]:.2f} | R2 ' + " ".join(f'{q} {v:.2f}' for q, v in out[k]["probe"].items()))
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__": main()
