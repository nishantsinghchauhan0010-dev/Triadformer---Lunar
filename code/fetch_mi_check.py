"""Kaguya MI FeO strip (Lemelin et al.; USGS, 59 m). Comparison only: the strip holds an unflagged constant wedge (21.94 wt%).
python fetch_mi_check.py <out.tif>      (about 13 min: the source is strip-stored, so whole rows are transferred)"""
import sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np, rasterio
from rasterio.windows import Window, from_bounds
URL = "/vsicurl/https://asc-pds-services.s3.us-west-2.amazonaws.com/mosaic/Lunar_MI_mineral_maps/Lunar_Kaguya_MIMap_MineralDeconv_FeOWeightPercent_50N50S.tif"
ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY=8, GDAL_HTTP_RETRY_DELAY=2, VSI_CACHE=False)
with rasterio.Env(**ENV), rasterio.open(URL) as s:
    w = from_bounds(15.915546, -39.691186, 17.043043, -24.740135, s.transform).round_offsets().round_lengths(); prof = s.profile; T = s.window_transform(w)
c0, r0, W, H = int(w.col_off), int(w.row_off), int(w.width), int(w.height); out = np.empty((H, W), np.float32); S = 5
def job(i):
    with rasterio.Env(**ENV), rasterio.open(URL) as s: out[i:i+S] = s.read(1, window=Window(c0, r0+i, W, min(S, H-i)))
with ThreadPoolExecutor(16) as ex: list(ex.map(job, range(0, H, S)))
with rasterio.open(sys.argv[1], "w", driver="GTiff", height=H, width=W, count=1, dtype="float32", crs=prof["crs"], transform=T, nodata=prof["nodata"], compress="lzw") as d: d.write(out, 1)
print("written", out.shape)
