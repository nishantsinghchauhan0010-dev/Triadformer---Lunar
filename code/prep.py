"""Build the co-registered patch file used by every experiment (submitted and corrected inputs side by side).

usage: python prep.py --iirs data.qub --hdr data.hdr --dem <tmc2 dtm>.tif --feo_rgb <ClrBinned>.tif \
                      --feo_wt clementine_feo_lucey2000_strip.tif --out ../data
All 261 patches are written; train.py selects patches, bands, masking and scaling per experiment.
"""
import argparse, csv, json, math
from pathlib import Path
import numpy as np, rasterio
from rasterio.warp import reproject, Resampling
from scipy.ndimage import distance_transform_edt

H, W, B, P = 5622, 250, 256, 64
NORTH, SOUTH, EAST, WEST = -24.790135, -39.641186, 16.993043, 15.965546
R_MOON = 1737400.0
MIN_VALID = 0.70                      # predeclared patch rule: >= 70 % valid DEM and FeO pixels
CRS = "+proj=longlat +R=1737400 +no_defs"
TR = rasterio.transform.from_bounds(WEST, SOUTH, EAST, NORTH, W, H)


def warp(path, band=1, masked=True, how=Resampling.bilinear):
    with rasterio.open(path) as s:
        if masked:
            out = np.full((H, W), np.nan, np.float32)
            reproject(rasterio.band(s, band), out, src_transform=s.transform, src_crs=s.crs, src_nodata=s.nodata,
                      dst_transform=TR, dst_crs=CRS, dst_nodata=np.nan, resampling=how)
        else:                         # exactly the call of the submitted notebook (no nodata handling)
            out = np.zeros((H, W), np.float32)
            reproject(rasterio.band(s, band), out, src_transform=s.transform, src_crs=s.crs,
                      dst_transform=TR, dst_crs=CRS, resampling=Resampling.bilinear)
    return out


def cut(a):
    return np.stack([a[r*P:(r+1)*P, c*P:(c+1)*P] for r in range(87) for c in range(3)])


def main():
    ap = argparse.ArgumentParser()
    for k in ("iirs", "hdr", "dem", "feo_rgb", "feo_wt", "out"): ap.add_argument("--" + k, required=True)
    ap.add_argument("--feo_mi", help="Kaguya MI FeO strip (fetch_mi_check.py); comparison only, never a model input")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    txt = Path(a.hdr).read_text(); wl = np.array([float(v) for v in txt.split("wavelength = {")[1].split("}")[0].split(",")])
    assert len(wl) == B
    cube = np.memmap(a.iirs, dtype="<f4", mode="r", shape=(B, H, W))

    dem_sub, dem = warp(a.dem, masked=False), warp(a.dem)
    feo_red = warp(a.feo_rgb, masked=False)
    feo = warp(a.feo_wt)                              # 200 m -> 80 x 105 m: bilinear over valid cells
    feo[(feo < 0) | (feo > 30)] = np.nan
    assert np.nanmin(dem) > -10000, "fill value leaked into the resampled DEM"

    # slope (for interpretation only)
    lat = NORTH - (np.arange(H) + .5) * (NORTH - SOUTH) / H
    dy = math.radians((NORTH - SOUTH) / H) * R_MOON
    dx = (math.radians((EAST - WEST) / W) * R_MOON * np.cos(np.radians(lat)))[:, None]
    gy, gx = np.gradient(dem.astype(np.float64)); slope = np.degrees(np.arctan(np.hypot(gx/dx, gy/dy))).astype(np.float32)

    vd, vf = cut(np.isfinite(dem)).mean((1, 2)), cut(np.isfinite(feo)).mean((1, 2))
    valid = (vd >= MIN_VALID) & (vf >= MIN_VALID)
    rows, cols = np.repeat(np.arange(87), 3), np.tile(np.arange(3), 87)

    # cross-track response: along-track mean of every detector column relative to the mean of all columns
    lines = np.zeros(H, bool)
    for r in np.unique(rows[valid]): lines[r*P:(r+1)*P] = True
    M = np.stack([np.nan_to_num(np.asarray(cube[b][lines], np.float64)).mean(0) for b in range(B)])
    destripe = np.where(M > 1e-6, M.mean(1, keepdims=True) / np.maximum(M, 1e-6), 1.0).astype(np.float32)

    X = np.empty((261, B, P, P), np.float16)
    for i, (r, c) in enumerate(zip(rows, cols)):
        X[i] = np.nan_to_num(cube[:, r*P:(r+1)*P, c*P:(c+1)*P])
    sub = np.nan_to_num(cube[:, ::10, ::10])
    ext = dict(iirs=[float(sub.min()), float(sub.max())], dem=[float(dem_sub.min()), float(dem_sub.max())],
               feo=[float(feo_red.min()), float(feo_red.max())])          # extrema used in the submitted version

    def fill(a):                      # nearest valid neighbour, model input only
        idx = distance_transform_edt(~np.isfinite(a), return_distances=False, return_indices=True)
        return a[tuple(idx)]
    D = cut(fill(dem)); F = cut(fill(feo)); mean_dem = float(np.nanmean(dem))
    D[vd == 0] = mean_dem             # patches without any elevation (used only by the 261-patch ladder step)
    np.savez(out / "strip_patches.npz", iirs=X, dem_sub=cut(dem_sub), feo_red=cut(feo_red), dem=D, feo=F,
             destripe=destripe, wl=wl, rows=rows, cols=cols, valid=valid, dem_frac=vd, feo_frac=vf,
             ext=json.dumps(ext))
    for n, arr in (("dem_m", dem), ("slope_deg", slope), ("feo_wt", feo), ("dem_submitted", dem_sub), ("feo_submitted_red", feo_red)):
        with rasterio.open(out / f"aligned_{n}.tif", "w", driver="GTiff", height=H, width=W, count=1, dtype="float32",
                           crs=CRS, transform=TR, nodata=np.nan, compress="lzw") as d: d.write(arr, 1)

    # patch table: physical quantities from valid pixels only, destriped reflectance
    spec = np.zeros((261, B), np.float32); sd = np.zeros_like(spec)
    for i, c in enumerate(cols):
        q = X[i].astype(np.float32) * destripe[:, None, c*P:(c+1)*P]; q = q.reshape(B, -1)
        spec[i], sd[i] = q.mean(1), q.std(1)
    np.savez(out / "patch_spectra.npz", mean=spec, std=sd, wl=wl)
    cd, cf, cs = cut(dem), cut(feo), cut(slope)
    with np.errstate(all="ignore"):
        import warnings; warnings.simplefilter("ignore")
        tab = dict(patch=np.arange(261), row=rows, col=cols, lat=NORTH-(rows*P+P/2)*(NORTH-SOUTH)/H,
                   lon=WEST+(cols*P+P/2)*(EAST-WEST)/W, dem_valid=vd, feo_valid=vf, kept=valid.astype(int),
                   elev=np.nanmean(cd, (1, 2)), slope=np.nanmean(cs, (1, 2)), feo=np.nanmean(cf, (1, 2)), feo_sd=np.nanstd(cf, (1, 2)))
    with open(out / "patch_table.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(tab); w.writerows(zip(*tab.values()))

    refl = (wl >= 800) & (wl <= 2500); sb = sub.reshape(B, -1).astype(np.float64); v = sb.var(1)
    old = (dem_sub - dem_sub.min()) / (dem_sub.max() - dem_sub.min()); ok = np.isfinite(dem) & (dem_sub > -10000)
    fp = cut(feo); q = fp[valid]; q = q[np.isfinite(q)]
    S = dict(n_bands=B, n_samples=W, n_lines=H, wl=[wl[0], wl[-1]], n_refl=int(refl.sum()), refl_wl=[wl[refl][0], wl[refl][-1]],
             refl_idx=[int(np.where(refl)[0][0]), int(np.where(refl)[0][-1])],
             var_share_beyond_2500=float(v[wl > 2500].sum()/v.sum()), zero_share_beyond_2500=float((sb[wl > 2500] == 0).mean()),
             bands_majority_zero=[float(x) for x in wl[(sb == 0).mean(1) > .5][[0, -1]]], n_bands_majority_zero=int(((sb == 0).mean(1) > .5).sum()),
             global_max=float(sub.max()), max_refl=float(sb[refl].max()), dem_fill_fraction=float(1-np.isfinite(dem).mean()),
             dem_range=[float(np.nanmin(dem)), float(np.nanmax(dem))], dem_mean=mean_dem, dem_sd=float(np.nanstd(dem)),
             submitted_valid_dem_norm=[float(old[ok].min()), float(old[ok].max())],
             patches_no_dem=int((vd == 0).sum()), patches_partial=int(((vd > 0) & (vd < 1)).sum()), patches_full=int((vd == 1).sum()),
             n_valid=int(valid.sum()), valid_rows=[int(rows[valid].min()), int(rows[valid].max())], valid_per_col=[int(valid[cols == c].sum()) for c in range(3)],
             lat_valid=[float(NORTH-rows[valid].min()*P*(NORTH-SOUTH)/H), float(NORTH-(rows[valid].max()+1)*P*(NORTH-SOUTH)/H)],
             feo_red_zero=float((feo_red == 0).mean()), feo_red_max_patches=float(cut(feo_red).max()), feo_red_p99=float(np.percentile(feo_red, 99)),
             feo_valid_fraction=float(np.isfinite(feo).mean()), feo_kept=[float(q.min()), float(np.median(q)), float(q.mean()), float(q.std()), float(q.max())],
             feo_patch_mean=[float(tab["feo"][valid].min()), float(tab["feo"][valid].max())], submitted_extrema=ext,
             destripe_range_refl=[float(destripe[refl].min()), float(destripe[refl].max())], line_m=dy, sample_m=float(dx[H//2, 0]))
    from analyze import band_params                # training-free check of IIRS band depths against Clementine FeO
    from scipy.stats import spearmanr
    bp = band_params(spec, wl); ok = valid
    S["bands"] = {k: dict(p5_50_95=[float(x) for x in np.percentile(v[ok], [5, 50, 95])], rho_feo=float(spearmanr(v[ok], tab["feo"][ok])[0])) for k, v in bp.items()}
    S["red_rho"] = float(spearmanr(cut(feo_red).mean((1, 2))[ok], tab["feo"][ok])[0])   # submitted layer against FeO
    if a.feo_mi:                                   # MI map holds an unflagged constant (21.94 wt%) wedge: mask it, then compare
        with rasterio.open(a.feo_mi) as s: mi, mt, mc = s.read(1), s.transform, s.crs
        const = mi.max(); gap = mi == const; mi = np.where(gap | (mi < 0), np.nan, mi).astype(np.float32); g, m = np.zeros((H, W), np.float32), np.full((H, W), np.nan, np.float32)
        kw = dict(src_transform=mt, src_crs=mc, dst_transform=TR, dst_crs=CRS)
        reproject(gap.astype(np.float32), g, resampling=Resampling.average, **kw)
        reproject(mi, m, resampling=Resampling.average, src_nodata=np.nan, dst_nodata=np.nan, **kw)
        m[g > 0] = np.nan; mp, fp2 = cut(m), cut(feo); k = valid & (np.isfinite(mp).mean((1, 2)) >= MIN_VALID)
        A2, B2 = (np.array([np.nanmean(np.where(np.isfinite(mp[i]), x[i], np.nan)) for i in np.where(k)[0]]) for x in (mp, fp2))
        S["mi"] = dict(constant=float(const), gap_fraction=float((g > .5).mean()), n_patches=int(k.sum()), rho=float(spearmanr(A2, B2)[0]), bias=float((A2-B2).mean()))
    (out / "audit.json").write_text(json.dumps(S, indent=1)); print(json.dumps(S, indent=1))


if __name__ == "__main__": main()
