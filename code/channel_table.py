"""Channel inclusion table (data/channel_table.csv): every IIRS band with its status and the reason for exclusion.
python channel_table.py --data ../data
"""
import argparse, csv
from pathlib import Path
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); D = Path(ap.parse_args().data)
N = np.load(D/"strip_patches.npz"); wl, X = N["wl"], N["iirs"][N["valid"]]
zero = np.array([(X[:, b] == 0).mean() for b in range(len(wl))]); n = 0
with open(D/"channel_table.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["band_index_0based", "wavelength_nm", "used", "reason_if_excluded", "zero_fraction_in_retained_patches"])
    for b, l in enumerate(wl):
        u = 800 <= l <= 2500; n += u
        w.writerow([b, f"{l:.1f}", int(u), "" if u else "below the nominal 0.8 um limit of the instrument" if l < 800 else "beyond 2.5 um: thermal correction not documented", f"{zero[b]:.4f}"])
print(n, "of", len(wl), "bands used")
