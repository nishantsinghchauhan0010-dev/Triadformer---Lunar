"""Runs every training job of the revision. Works on Kaggle, Colab, or any CUDA machine.
Finds strip_patches.npz and train.py by itself, uses one process per GPU, resumes after an interruption, and
writes triadformer_runs.zip.    python run_training.py [--out DIR] [--prev DIR_OR_ZIP_WITH_EARLIER_RUNS]
"""
import argparse, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--out", default=""); ap.add_argument("--prev", default=""); ap.add_argument("--root", default=""); a, _ = ap.parse_known_args()
roots = [Path(p) for p in (a.root, "/kaggle/input", "/content", Path(__file__).resolve().parent.parent if "__file__" in globals() else ".") if p and Path(p).exists()]
def find(n):
    for r in roots:
        h = sorted(r.rglob(n))
        if h: return h[0]
    sys.exit(f"{n} not found below {roots}")
data, train = find("strip_patches.npz"), find("train.py")
W = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd(); out = Path(a.out).resolve() if a.out else W/"runs"; out.mkdir(parents=True, exist_ok=True)
if a.prev:
    if a.prev.endswith(".zip"): zipfile.ZipFile(a.prev).extractall(out)
    else: [shutil.copy(f, out) for f in Path(a.prev).rglob("*__s?.*")]
import torch
n = torch.cuda.device_count(); assert n, "no GPU: switch the accelerator on (T4 x2 preferred)"; print(n, "GPU(s):", torch.cuda.get_device_name(0), "| torch", torch.__version__, flush=True)
base = [sys.executable, "-u", str(train), "--data", str(data), "--out", str(out)]
jobs = [["--stage", "all", "--models", "uni3d"], ["--stage", "all", "--skip", "uni3d"]]      # the 3D-CNN is the slow model
t = time.time()
def start(j, g): return subprocess.Popen(base+j, cwd=train.parent, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g)})
if n > 1: bad = [p.wait() for p in [start(j, i) for i, j in enumerate(jobs)]]
else: bad = [start(j, 0).wait() for j in jobs[::-1]]
if any(bad): print("a job failed; run again to resume", bad)
else: subprocess.run(base+["--stage", "timing"], cwd=train.parent, env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"}, check=True)   # alone on the GPU
k = len(list(out.glob("*__s?.json"))); z = W/"triadformer_runs.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f: [f.write(p, p.name) for p in sorted(out.iterdir()) if p.suffix in (".json", ".npz")]
print(f"{k}/278 runs, {(time.time()-t)/60:.0f} min -> {z}")
sys.exit(1 if any(bad) or k != 278 else 0)
