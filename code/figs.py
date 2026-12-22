"""Figures. python figs.py --data ../data --analysis ../results/analysis --runs ../results/runs --out ../paper/figures [--inputs_only]"""
import argparse, csv, json
from pathlib import Path
import numpy as np, rasterio, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
ap = argparse.ArgumentParser()
for k in ("data", "analysis", "runs", "out"): ap.add_argument("--"+k, required=True)
ap.add_argument("--inputs_only", action="store_true"); a = ap.parse_args()
D, O = Path(a.data), Path(a.out); O.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": .6, "savefig.dpi": 300, "savefig.bbox": "tight"})
E_, W_, N_, S_ = 16.993043, 15.965546, -24.790135, -39.641186; EXT = [W_, E_, S_, N_]; KM = 1737.4*np.pi/180
T = {k: np.array(v, float) for k, v in zip(*(lambda q: (q[0], zip(*q[1:])))(list(csv.reader(open(D/"patch_table.csv")))))}
rd = lambda n: rasterio.open(D/f"aligned_{n}.tif").read(1)
COL = ["#4477AA", "#EE6677", "#228833", "#CCBB44", "#66CCEE", "#AA3377", "#BBBBBB", "#222255", "#EE8866", "#44AA99"]


def axmap(ax, title, first=False, asp=3.2):
    ax.set_title(title, fontsize=8); ax.set_xlabel(r"Longitude ($^\circ$E)"); ax.set_xticks([16.2, 16.8]); ax.set_aspect("auto"); ax.set_xlim(W_, E_); ax.set_ylim(S_, N_)
    ax.set_yticks(range(-39, -24, 2)); ax.set_yticklabels([str(-v) for v in range(-39, -24, 2)] if first else []); 
    if first: ax.set_ylabel(r"Latitude ($^\circ$S)")


def scalebar(ax, lo=S_, hi=N_):                  # cross-track and along-track axes have different scales
    import matplotlib.patheffects as pe; W = [pe.withStroke(linewidth=2.2, foreground="white")]; u = (hi-lo)/(N_-S_)
    y = lo+.75*u; x = W_+.12; L = 10/(KM*np.cos(np.radians(32))); kw = dict(color="k", lw=1.8, path_effects=[pe.withStroke(linewidth=3.6, foreground="white")], solid_capstyle="butt")
    ax.plot([x, x+L], [y, y], **kw); ax.text(x+L+.04, y, "10 km", va="center", fontsize=6, path_effects=W)
    ax.plot([x, x], [y+.5*u, y+.5*u+50/KM], **kw); ax.text(x+.06, y+.5*u+25/KM, "50 km", va="center", fontsize=6, path_effects=W)
    ax.annotate("N", (E_-.12, hi-.25*u), (E_-.12, hi-1.25*u), ha="center", fontsize=7, path_effects=W, arrowprops=dict(arrowstyle="-|>", lw=.8))


def inputs():
    raw, dem, red, feo = rd("dem_submitted"), rd("dem_m"), rd("feo_submitted_red"), rd("feo_wt"); q = np.s_[::6, ::2]
    f, ax = plt.subplots(1, 6, figsize=(7.4, 5.6), gridspec_kw=dict(wspace=.28)); kw = dict(extent=EXT, aspect="auto", interpolation="nearest")
    def bar(im, i, l): c = f.colorbar(im, ax=ax[i], orientation="horizontal", pad=.1, fraction=.035); c.set_label(l, fontsize=7); c.ax.tick_params(labelsize=6); c.ax.locator_params(nbins=3)
    n = (raw+32768)/(raw.max()+32768)
    bar(ax[0].imshow(n[q], cmap="viridis", vmin=0, vmax=1, **kw), 0, "normalized"); axmap(ax[0], "(a) DEM, fill\nincluded", True)
    bar(ax[1].imshow(np.isfinite(dem)[q], cmap=ListedColormap(["#CC6677", "#DDDDDD"]), vmin=0, vmax=1, **kw), 1, "0 fill, 1 valid"); axmap(ax[1], "(b) valid-data\nmask")
    ax[2].set_facecolor("white"); bar(ax[2].imshow(dem[q], cmap="cividis", **kw), 2, "elevation (m)"); axmap(ax[2], "(c) corrected\nDEM"); scalebar(ax[2])
    bar(ax[3].imshow(red[q], cmap="inferno", vmax=75, **kw), 3, "display value"); axmap(ax[3], "(d) FeO colour\nrendering, red")
    bar(ax[4].imshow(feo[q], cmap="inferno", vmin=3, vmax=12, **kw), 4, r"FeO (wt%)"); axmap(ax[4], "(e) Clementine\nFeO abundance")
    g = T["dem_valid"].reshape(87, 3); e = [W_, W_+192*(E_-W_)/250, N_-5568*(N_-S_)/5622, N_]
    bar(ax[5].imshow(g, cmap="Greys_r", vmin=0, vmax=1, extent=e, aspect="auto", interpolation="nearest"), 5, "valid DEM fraction"); axmap(ax[5], "(f) patches\nretained")
    k = T["kept"].reshape(87, 3).any(1); r = np.where(k)[0]; y0, y1 = N_-r[0]*64*(N_-S_)/5622, N_-(r[-1]+1)*64*(N_-S_)/5622; ax[5].plot([e[0], e[1], e[1], e[0], e[0]], [y0, y0, y1, y1, y0], color="#CC3311", lw=1.5)
    u = np.array_split(np.arange(r[0], r[-1]+1), 5)
    for b in u[1:]: yy = N_-b[0]*64*(N_-S_)/5622; ax[5].plot(e[:2], [yy, yy], "--", color="#0077BB", lw=.9)
    f.savefig(O/"fig_inputs.pdf"); plt.close(f)


def spectra_quality():
    s = np.load(D/"patch_spectra.npz"); wl = s["wl"]/1000; m = s["mean"]; k = T["kept"] == 1; f, ax = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw=dict(wspace=.25))
    for x, sel, t in ((ax[0], wl > 0, "(a) all 256 bands"), (ax[1], (wl >= .8) & (wl <= 2.5), r"(b) 101 bands used, 0.8$-$2.5 $\mu$m")):
        lo, md, hi = np.percentile(m[k][:, sel], [5, 50, 95], axis=0); x.fill_between(wl[sel], lo, hi, color="#4477AA", alpha=.3, lw=0, label="5th$-$95th percentile of patches"); x.plot(wl[sel], md, color="#4477AA", lw=1.2, label="median patch"); x.set_title(t, fontsize=8); x.set_xlabel(r"Wavelength ($\mu$m)"); x.grid(alpha=.25, lw=.4)
    ax[0].axvspan(2.5, wl[-1], color="#CC6677", alpha=.15, lw=0); ax[0].text(3.75, ax[0].get_ylim()[1]*.93, "excluded", ha="center", fontsize=7); ax[0].set_ylabel("Reflectance"); ax[1].legend(fontsize=6, loc="upper left"); f.savefig(O/"fig_bands.pdf"); plt.close(f)


def results():
    N = json.loads((Path(a.analysis)/"numbers.json").read_text()); nm = dict(uni2d="2D-CNN", uni3d="3D-CNN", early="Early fusion", late="Late fusion", late_matched="Matched fusion", triad="TriadFormer", triad_res="TriadFormer-R"); K = range(4, 16)
    f, ax = plt.subplots(1, 4, figsize=(7.4, 2.3), gridspec_kw=dict(wspace=.42))
    for x, (q, t) in zip(ax, (("sil", r"Silhouette $\uparrow$"), ("db", r"Davies$-$Bouldin $\downarrow$"), ("ari", r"ARI (initializations) $\uparrow$"), ("min_size", "Smallest unit (patches)"))):
        for i, (m, l) in enumerate(nm.items()):
            if m in N["ksweep"]: x.plot(K, [N["ksweep"][m][str(k)][q][0] for k in K], marker="osv^D*P"[i], ms=3, lw=1.6 if "triad" in m else .9, color=COL[i if i < 6 else 7], label=l)
        x.axvline(10, color="k", lw=.6, ls=":"); x.set_title(t, fontsize=7); x.set_xlabel("$K$"); x.grid(alpha=.25, lw=.4)
    ax[0].legend(fontsize=5.5, ncol=7, loc="upper left", bbox_to_anchor=(0, -.3), frameon=False); f.savefig(O/"fig_ksweep.pdf"); plt.close(f)
    s = np.load(D/"patch_spectra.npz"); wl = s["wl"]; b = (wl >= 800) & (wl <= 2500); x = wl[b]/1000
    for ref in N["units"]:
        u = np.load(Path(a.analysis)/f"units_{ref}.npz"); l = u["label"]; M = s["mean"][u["keep"]][:, b]
        f, ax = plt.subplots(2, 5, figsize=(7.4, 3.6), sharex=True, sharey="row", gridspec_kw=dict(wspace=.12, hspace=.32)); sc = M/M[:, np.abs(x-1.5).argmin()][:, None]; md = np.median(sc, 0)
        for c, q in zip(range(10), ax.flat):
            Y = sc[l == c]/md; q.axhline(1, color="k", lw=.5, ls=":"); q.axvspan(1.7, 2.4, color="#BBBBBB", alpha=.25, lw=0)
            q.fill_between(x, Y.mean(0)-Y.std(0), Y.mean(0)+Y.std(0), color=COL[c], alpha=.3, lw=0); q.plot(x, Y.mean(0), color=COL[c], lw=1.2); q.set_title(f"unit {c} (n = {(l==c).sum()})", fontsize=7); q.grid(alpha=.2, lw=.4)
        for q in ax[1]: q.set_xlabel(r"Wavelength ($\mu$m)", fontsize=7)
        for q in ax[:, 0]: q.set_ylabel("Relative reflectance", fontsize=7)
        f.savefig(O/f"fig_unit_spectra_{ref}.pdf"); plt.close(f)
        f, ax = plt.subplots(1, 4, figsize=(7.2, 4.8), gridspec_kw=dict(wspace=.25)); r0, r1 = int(u["row"].min()), int(u["row"].max()); g = np.full((87, 3), np.nan); g[u["row"].astype(int), u["col"].astype(int)] = l
        e = [W_, W_+192*(E_-W_)/250, N_-5568*(N_-S_)/5622, N_]; y = lambda r: N_-r*64*(N_-S_)/5622
        im = ax[0].imshow(g, cmap=ListedColormap(COL), vmin=-.5, vmax=9.5, extent=e, aspect="auto", interpolation="nearest"); axmap(ax[0], "(a) latent units", True); scalebar(ax[0], y(r1+1), y(r0)); f.colorbar(im, ax=ax[0], orientation="horizontal", pad=.1, fraction=.035, ticks=range(10)).ax.tick_params(labelsize=6)
        for i, (n, t, cm, kw) in enumerate((("feo_wt", "(b) FeO (wt%)", "inferno", dict(vmin=3, vmax=12)), ("dem_m", "(c) elevation (m)", "cividis", {}))):
            im = ax[i+1].imshow(rd(n)[::6, ::2], cmap=cm, extent=EXT, aspect="auto", **kw); axmap(ax[i+1], t); f.colorbar(im, ax=ax[i+1], orientation="horizontal", pad=.1, fraction=.035).ax.tick_params(labelsize=6)
        for q in ax[:3]: q.set_ylim(y(r1+1), y(r0))
        bx = ax[3].boxplot([T["feo"][u["keep"]][l == c] for c in range(10)], orientation="horizontal", patch_artist=True, widths=.6, flierprops=dict(ms=2), medianprops=dict(color="k"))
        for p, c in zip(bx["boxes"], COL): p.set_facecolor(c)
        ax[3].set_yticklabels(range(10)); ax[3].invert_yaxis(); ax[3].set_xlabel("Patch-mean FeO (wt%)"); ax[3].set_title("(d) FeO by unit", fontsize=8); f.savefig(O/f"fig_units_{ref}.pdf"); plt.close(f)


inputs(); spectra_quality()
if not a.inputs_only: results()
print("figures:", sorted(p.name for p in O.glob("*.pdf")))
