"""FeO (wt%) for the study strip, computed from calibrated Clementine UVVIS reflectance.

Reads only the needed rows of the USGS 200 m five-band mosaic (int16; reflectance = DN*0.000137 - 0.00103) and
applies the Lucey et al. (2000) algorithm to the 750 and 950 nm bands:
    theta = -arctan[(R950/R750 - 1.19) / (R750 - 0.08)],  FeO = 17.427*theta - 7.565
Cells holding a reserved special value (DN <= -32752) in either band, and cells with R750 <= 0.08, are written as NaN.   usage: python fetch_feo.py <out.tif> [--sites]
"""
import math, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, rasterio
from rasterio.windows import Window

URL = "/vsicurl/https://asc-pds-services.s3.us-west-2.amazonaws.com/mosaic/Lunar_Clementine_UVVIS_WarpMosaic_5Bands_200m.tif"
ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY=8, GDAL_HTTP_RETRY_DELAY=2, VSI_CACHE=False, GDAL_CACHEMAX=64)
SCALE, OFFSET, NODATA, M = 0.000137, -0.00103, -32752, math.radians(1)*1737400
NORTH, SOUTH, EAST, WEST = -24.790135, -39.641186, 16.993043, 15.965546
SITES = dict(A11=(.674, 23.473), A12=(-3.012, -23.422), A14=(-3.645, -17.471), A15=(26.132, 3.634), A16=(-8.973, 15.500), A17=(20.191, 30.772))


def read(band, r, c, h, w):
    with rasterio.Env(**ENV), rasterio.open(URL) as s:
        a = s.read(band, window=Window(c, r, w, h)).astype(np.float32)
    a[a <= NODATA] = np.nan       # -32768...-32752 are reserved special values (null, saturation)
    return a*SCALE + OFFSET


def lucey(r750, r950):
    ok = r750 > 0.08                                  # the angle is undefined below the origin of the algorithm (deep shadow)
    with np.errstate(all="ignore"): f = 17.427*-np.arctan((r950/r750 - 1.19)/(r750 - 0.08)) - 7.565
    return np.where(ok, f, np.nan).astype(np.float32)


with rasterio.Env(**ENV), rasterio.open(URL) as s:
    tr, crs = s.transform, s.crs
rc = lambda la, lo: (int((tr.f - la*M)/-tr.e), int((lo*M - tr.c)/tr.a))
if "--sites" in sys.argv:
    def site(kv):
        r, c = rc(*kv[1]); p, q = (read(b, r-7, c-7, 15, 15) for b in (2, 4)); f = lucey(p, q)
        return f"{kv[0]}: R750 {np.nanmedian(p):.3f}  R950/R750 {np.nanmedian(q/p):.3f}  FeO median (3x3 km) {np.nanmedian(f):.1f} wt%"
    with ThreadPoolExecutor(6) as ex: print("\n".join(ex.map(site, SITES.items())))
    sys.exit()
(r0, c0), (r1, c1) = rc(NORTH+.05, WEST-.05), rc(SOUTH-.05, EAST+.05); h, w, S = r1-r0, c1-c0, 25; t = time.time()
R = {b: np.empty((h, w), np.float32) for b in (2, 4)}
def job(j): b, i = j; n = min(S, h-i); R[b][i:i+n] = read(b, r0+i, c0, n, w)
jobs = [(b, i) for b in R for i in range(0, h, S)]
with ThreadPoolExecutor(12) as ex:
    for k, _ in enumerate(ex.map(job, jobs)):
        if k % 20 == 0: print(f"{k}/{len(jobs)} {time.time()-t:.0f}s", flush=True)
feo = lucey(R[2], R[4]); T = rasterio.Affine(tr.a, 0, tr.c + c0*tr.a, 0, tr.e, tr.f + r0*tr.e)
with rasterio.open(sys.argv[1], "w", driver="GTiff", height=h, width=w, count=3, dtype="float32", crs=crs, transform=T, nodata=np.nan, compress="lzw") as d:
    for i, (n, a) in enumerate((("FeO wt% (Lucey et al. 2000)", feo), ("R750", R[2]), ("R950", R[4])), 1): d.write(a, i); d.set_band_description(i, n)
print("written", feo.shape, "FeO", np.nanpercentile(feo, [0, 1, 50, 99, 100]).round(2), "nan%", 100*np.isnan(feo).mean())
