"""Train one configuration or a whole plan. Every run writes <tag>.json and <tag>.npz (latents, attention weights).
python train.py --data ../data/strip_patches.npz --out ../results/runs            # full plan, resumes automatically
python train.py --data ... --out ... --stage main --smoke                          # code check only
"""
import argparse, json, math, time
from pathlib import Path
import numpy as np, torch
from models import build, n_params, macs

BASE = dict(model="triad", bands="refl", dem="masked", feo="wt", patches="valid", destripe=True, norm="band",
            lam=0.1, split="random", fold=0, shuffle="", seed=0, epochs=65, lr=1e-4, wd=1e-5, bs=4, acc=4, sched="const")
MAIN = ["uni2d", "uni3d", "early", "late", "late_matched", "triad", "triad_res"]
V2 = ["uni2d", "early", "late_matched", "triad", "triad_res", "late_matched_s", "triad_s"]   # stage "v2": new recipe, same rule for all
RECIPE2 = dict(epochs=300, lr=1e-3, bs=8, acc=1, sched="cos")
SUBMITTED = dict(bands="all", dem="raw", feo="red", patches="all", destripe=False, norm="global")
LADDER = {                                         # one correction added at a time
    "L0": SUBMITTED,
    "L1": {**SUBMITTED, "dem": "masked"},
    "L2": {**SUBMITTED, "dem": "masked", "patches": "valid"},
    "L3": {**SUBMITTED, "dem": "masked", "patches": "valid", "feo": "wt"},
    "L4": {**SUBMITTED, "dem": "masked", "patches": "valid", "feo": "wt", "bands": "refl"},
}                                                  # L5 = BASE (adds destriping and per-band scaling) = stage "main"

def plan(stage):
    S = range(5); o = []
    add = lambda st, name, **k: o.append(dict(BASE, **k, stage=st, name=name))
    for s in S:
        for m in MAIN: add("main", m, model=m, seed=s)
    for s in S:
        for m in ["triad_dem", "triad_feo", "res_dem", "res_feo", "triad_constctx", "res_constctx", "triad_constq"]: add("ablation", m, model=m, seed=s)
        for sh in ["dem", "feo", "demfeo"]:
            for m in ["triad", "triad_res"]: add("ablation", f"{m}-shuf_{sh}", model=m, shuffle=sh, seed=s)
    for L, c in LADDER.items():
        for s in range(3):
            for m in ["uni2d", "uni3d", "early", "late", "triad"]:
                if m.startswith("uni") and L in ("L1", "L3"): continue      # only the context changes: identical to L0 / L2
                add("ladder", f"{L}-{m}", **{**c, "model": m, "seed": s})
    for s in S:                                    # five contiguous blocks, one fold per seed
        for m in MAIN: add("block", m, model=m, split="block", fold=s, seed=s)
    for s in S:
        for m in ["triad", "triad_res"]:
            for l in [0.0, 0.05, 0.2, 0.5]: add("lambda", f"{m}-lam{l}", model=m, lam=l, seed=s)
            add("input", f"{m}-all_bands", model=m, bands="all", seed=s)
            add("input", f"{m}-no_destripe", model=m, destripe=False, seed=s)
            add("input", f"{m}-global_norm", model=m, norm="global", seed=s)
            add("input", f"{m}-feo_red", model=m, feo="red", seed=s)
    for s in S:                                    # v2: longer scheduled training x (band | albedo) input scaling, all models alike
        for m in V2:
            for nm in ("band", "albedo"): add("v2", f"{m}-{nm}", model=m, norm=nm, seed=s, **RECIPE2)
        # added to the supplied plan: controls required by test T2, and the two remaining baselines, all with the same recipe
        for nm in ("band", "albedo"):
            for m in ("triad_s", "late_matched_s"):
                for sh in ("dem", "feo", "demfeo"): add("v2ctl", f"{m}-{nm}-shuf_{sh}", model=m, norm=nm, shuffle=sh, seed=s, **RECIPE2)
            add("v2", f"late-{nm}", model="late", norm=nm, seed=s, **RECIPE2)
        add("v2", "uni3d-band", model="uni3d", norm="band", seed=s, **RECIPE2)
        # post hoc (added after the v2 results were seen): does the albedo result of the two-token TriadFormer depend on correct context?
        for sh in ("dem", "feo", "demfeo"): add("v2post", f"triad-albedo-shuf_{sh}", model="triad", norm="albedo", shuffle=sh, seed=s, **RECIPE2)
        add("v2post", "triad_constctx-albedo", model="triad_constctx", norm="albedo", seed=s, **RECIPE2)
    for s in range(5, 15):                         # v3: confirmation of the albedo Silhouette result on unused seeds (rule in SUCCESS_RULE_V3.md)
        for r, kw in (("300", RECIPE2), ("65", {})):
            for m in ("uni2d", "early", "late", "late_matched", "triad", "triad_res", "triad_constctx"): add("v3", f"{m}-e{r}", model=m, norm="albedo", seed=s, **kw)
            for sh in ("feo", "demfeo"): add("v3", f"triad-e{r}-shuf_{sh}", model="triad", norm="albedo", shuffle=sh, seed=s, **kw)
    for r in o: r["tag"] = f"{r['stage']}__{r['name']}__s{r['seed']}"
    assert len({r["tag"] for r in o}) == len(o)
    return [r for r in o if stage == r["stage"] or (stage == "all" and not r["stage"].startswith(("v2", "v3")))]   # "all" is unchanged: v2 only on request

def splits(c, keep, rows):
    n = len(keep)
    if c["split"] == "random":                     # same generator as the submission (seed 42), identical for all models
        p = torch.randperm(n, generator=torch.Generator().manual_seed(42)).numpy(); k = int(.8*n); return np.sort(p[:k]), np.sort(p[k:])
    u = np.unique(rows[keep]); blk = np.array_split(u, 5)[c["fold"]]; r = rows[keep]      # contiguous block, 1-row buffer
    return np.where((r < blk[0]-1) | (r > blk[-1]+1))[0], np.where((r >= blk[0]) & (r <= blk[-1]))[0]

def load(c, N):
    wl, rows, cols = N["wl"], N["rows"], N["cols"]; ext = json.loads(str(N["ext"]))
    keep = np.where(N["valid"])[0] if c["patches"] == "valid" else np.arange(261)
    b = np.where((wl >= 800) & (wl <= 2500))[0] if c["bands"] == "refl" else np.arange(256)
    X = N["iirs"][keep][:, b].astype(np.float32)
    if c["destripe"]:
        for i, p in enumerate(keep): X[i] *= N["destripe"][b][:, None, cols[p]*64:(cols[p]+1)*64]
    if c["norm"] == "albedo":                      # remove per-pixel brightness; spectra keep only their shape
        X = X / (X.mean(1, keepdims=True) + 1e-6)
    tr, va = splits(c, keep, rows)
    if c["norm"] in ("band", "albedo"):                        # robust per-band extrema from training patches only
        lo, hi = np.percentile(X[tr].transpose(1, 0, 2, 3).reshape(len(b), -1)[:, ::4], [.1, 99.9], axis=1).astype(np.float32)
    elif c["bands"] == "all": lo, hi = (np.full(len(b), v, np.float32) for v in ext["iirs"])
    else: lo, hi = (np.full(len(b), v, np.float32) for v in (X[tr].min(), X[tr].max()))
    Xn = (X - lo[None, :, None, None]) / (hi - lo)[None, :, None, None]
    if c["norm"] in ("band", "albedo"): Xn = np.clip(Xn, 0, 1)
    def ctx(kind, raw_key, key, e):
        a = N[raw_key if kind in ("raw", "red") else key][keep].astype(np.float32)
        l, h = e if kind in ("raw", "red") else (a[tr].min(), a[tr].max())
        return (a - l) / (h - l)
    D, F = ctx(c["dem"], "dem_sub", "dem", ext["dem"]), ctx(c["feo"], "feo_red", "feo", ext["feo"])
    perm = np.random.default_rng(1000 + c["seed"])
    if "dem" in c["shuffle"]: D = D[perm.permutation(len(D))]       # whole patches permuted: breaks co-registration only
    if "feo" in c["shuffle"]: F = F[perm.permutation(len(F))]
    return keep, b, Xn, D[:, None], F[:, None], lo, hi, tr, va

def sam(p, t): 
    return torch.acos(torch.clamp((p*t).sum(1) / (p.norm(dim=1)*t.norm(dim=1) + 1e-7), -1, 1))

def run(c, N, out, dev, smoke=False):
    f = out / (c["tag"] + ".json")
    if f.exists(): return
    torch.manual_seed(c["seed"]); np.random.seed(c["seed"]); amp = dev.type == "cuda"
    keep, b, X, D, F, lo, hi, tr, va = load(c, N)
    X, D, F = (torch.from_numpy(np.ascontiguousarray(a)).to(dev) for a in (X, D, F))
    L, R = (torch.from_numpy(a).to(dev)[None, :, None, None] for a in (lo, hi - lo))
    m = build(c["model"], len(b)).to(dev); opt = torch.optim.AdamW(m.parameters(), lr=c["lr"], weight_decay=c["wd"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=c["epochs"]) if c["sched"] == "cos" else None
    sc = torch.amp.GradScaler("cuda", enabled=amp); g = torch.Generator().manual_seed(c["seed"]); hist = []; t0 = time.time()

    def evaluate(ix):
        m.eval(); s = np.zeros(4); n = 0; pt = []
        with torch.no_grad():
            for k in range(0, len(ix), c["bs"]):
                j = torch.as_tensor(ix[k:k+c["bs"]], device=dev); y, _ = m(X[j], D[j], F[j]); x = X[j]; ry, rx = y*R+L, x*R+L
                v = torch.stack([((y-x)**2).mean((1, 2, 3)), sam(y, x).mean((1, 2)), ((ry-rx)**2).mean((1, 2, 3)), sam(ry, rx).mean((1, 2))], 1).cpu().double().numpy()
                s += v.sum(0); n += len(v); pt.append(v)
        s /= n; return dict(mse=s[0], sam=s[1], rmse_refl=math.sqrt(s[2]), sam_refl=s[3]), np.concatenate(pt)

    E = 1 if smoke else c["epochs"]
    for ep in range(E):
        m.train(); p = torch.randperm(len(tr), generator=g).numpy(); opt.zero_grad(); tl = 0; nb = math.ceil(len(tr)/c["bs"])
        if smoke: nb = 4
        for i in range(nb):
            j = torch.as_tensor(tr[p[i*c["bs"]:(i+1)*c["bs"]]], device=dev)
            with torch.autocast(dev.type, enabled=amp):
                y, _ = m(X[j], D[j], F[j]); loss = ((y-X[j])**2).mean() + c["lam"]*sam(y.float(), X[j]).mean()
            sc.scale(loss/c["acc"]).backward(); tl += loss.item()
            if (i+1) % c["acc"] == 0 or i+1 == nb: sc.step(opt); sc.update(); opt.zero_grad()
        if sched: sched.step()
        if (ep+1) % 5 == 0 or ep in (0, E-1): hist.append(dict(epoch=ep+1, train_loss=tl/nb, **{"val_"+k: v for k, v in evaluate(va)[0].items()}))
    secs = time.time() - t0
    vm, pv = evaluate(va); tm, _ = evaluate(tr); m.eval(); zs, ws = [], []
    with torch.no_grad():
        for k in range(0, len(keep), 16):
            s_ = slice(k, k+16); zs.append(m(X[s_], D[s_], F[s_])[1].float().cpu().numpy())
            if hasattr(m, "encode"): ws.append(m.encode(X[s_], D[s_], F[s_])[1].float().cpu().numpy())
        # reference predictors on the validation patches: training-mean cube, and each patch's own mean spectrum
        mc = X[torch.as_tensor(tr, device=dev)].mean(0, keepdim=True); x = X[torch.as_tensor(va, device=dev)]; pm = x.mean((2, 3), keepdim=True).expand_as(x)
        ref = {n_: dict(mse=((q-x)**2).mean().item(), sam=sam(q, x).mean().item(), sam_refl=sam(q*R+L, x*R+L).mean().item()) for n_, q in (("mean_cube", mc), ("patch_mean", pm))}
        ops = macs(m, X[:1], D[:1], F[:1])
    z = np.concatenate(zs); assert np.isfinite(z).all(), "non-finite latents"
    np.savez(out / (c["tag"] + ".npz"), z=z, keep=keep, tr=tr, va=va, val_patch=pv, **(dict(att=np.concatenate(ws)) if ws else {}))
    if c["stage"] == "main" and c["seed"] == 0:
        torch.save(m.state_dict(), out / (c["tag"] + ".pt"))
        if c["model"].startswith("triad"):         # reconstructions for the example spectrum and SAM histogram
            with torch.no_grad(): y = torch.cat([m(X[[i]], D[[i]], F[[i]])[0] for i in va]); 
            np.savez_compressed(out / (c["tag"] + "__recon.npz"), sam=sam(y*R+L, x*R+L).cpu().numpy(), x=(x*R+L)[:, :, ::8, ::8].cpu().numpy(), y=(y*R+L)[:, :, ::8, ::8].cpu().numpy(), bands=b)
    f.write_text(json.dumps(dict(cfg=c, n=len(keep), n_train=len(tr), n_val=len(va), n_bands=len(b), params=n_params(m), macs=ops, val=vm, train=tm, ref=ref, history=hist,
                                 seconds=secs, device=torch.cuda.get_device_name() if amp else dev.type, torch=torch.__version__, smoke=smoke), indent=1))

def timing(N, out, dev, names=MAIN):
    """Inference and training time per batch of four, FP32, and peak memory, for the seven compared autoencoders."""
    res = {}; sync = torch.cuda.synchronize if dev.type == "cuda" else (torch.mps.synchronize if dev.type == "mps" else lambda: None)
    for n in names:
        m = build(n, 101).to(dev); x, d, f = torch.rand(4, 101, 64, 64, device=dev), *(torch.rand(4, 1, 64, 64, device=dev) for _ in range(2))
        if dev.type == "cuda": torch.cuda.reset_peak_memory_stats()
        def t(fn, k=50):
            for _ in range(10): fn()
            sync(); a = time.time(); [fn() for _ in range(k)]; sync(); return (time.time()-a)/k*1e3
        m.eval()
        with torch.no_grad(): inf = t(lambda: m(x, d, f))
        mem = torch.cuda.max_memory_allocated()/2**30 if dev.type == "cuda" else None
        m.train(); opt = torch.optim.AdamW(m.parameters(), 1e-4)
        def st(): opt.zero_grad(); ((m(x, d, f)[0]-x)**2).mean().backward(); opt.step()
        res[n] = dict(params=n_params(m), macs=macs(m, x[:1], d[:1], f[:1]), infer_ms=inf, train_ms=t(st), mem_gib=mem)
    (out / "timing.json").write_text(json.dumps(dict(device=torch.cuda.get_device_name() if dev.type == "cuda" else dev.type, torch=torch.__version__, models=res), indent=1))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--stage", default="all"); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--one_seed", action="store_true")
    ap.add_argument("--models", default="", help="comma list: only these models"); ap.add_argument("--skip", default="", help="comma list: leave these models out"); a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); N = dict(np.load(a.data)); P = plan(a.stage)
    if a.one_seed: P = [c for c in P if c["seed"] == 0]
    if a.models: P = [c for c in P if c["model"] in a.models.split(",")]
    P = [c for c in P if c["model"] not in a.skip.split(",")]
    print(len(P), "runs on", dev, flush=True); t = time.time()
    for i, c in enumerate(P):
        run(c, N, out, dev, a.smoke); print(f"[{i+1}/{len(P)}] {c['tag']} {time.time()-t:.0f}s", flush=True)
    if a.stage == "timing" or (a.stage in ("all", "main") and not (a.models or a.skip or a.smoke)): timing(N, out, dev)
