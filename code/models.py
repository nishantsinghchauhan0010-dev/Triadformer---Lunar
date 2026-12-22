"""TriadFormer, its ablations, and the comparison autoencoders. All share a 64-D latent vector."""
import torch, torch.nn as nn, torch.nn.functional as F
Z = 64
HID_S = 279          # parameter-matches TriadS (1,942,053 vs 1,942,028 weights at 101 bands)


def block2(i, m, o):
    return nn.Sequential(nn.Conv2d(i, m, 3, padding=1), nn.BatchNorm2d(m), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Conv2d(m, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten())


class Enc(nn.Module):
    def __init__(s, i, m, o, out): super().__init__(); s.conv = block2(i, m, o); s.fc = nn.Linear(o, out)
    def forward(s, x): return s.fc(s.conv(x))


def iirs_enc(b, out=256): return Enc(b, 128, 64, out)
def ctx_enc(out=128): return Enc(1, 16, 32, out)


class CtxTok(nn.Module):
    """Context encoder that keeps a g x g grid of tokens (n, g*g, 256) instead of one pooled vector.
    A learned position embedding tells the attention where in the patch a token comes from."""
    def __init__(s, g=4):
        super().__init__(); s.g = g
        s.conv = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.AdaptiveAvgPool2d(g))
        s.proj, s.pos = nn.Linear(32, 256), nn.Parameter(torch.zeros(1, g*g, 256))
    def forward(s, x): return s.proj(s.conv(x).flatten(2).transpose(1, 2)) + s.pos


class Dec(nn.Module):
    def __init__(s, b):
        super().__init__(); s.fc = nn.Linear(Z, 64*16*16)
        s.net = nn.Sequential(nn.ConvTranspose2d(64, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.ReLU(),
                              nn.ConvTranspose2d(128, b, 4, 2, 1), nn.Sigmoid())
    def forward(s, z): return s.net(s.fc(z).view(-1, 64, 16, 16))


class Triad(nn.Module):
    """HSI-query cross-attention over the context tokens.
    ctx: which context tokens exist; residual: z from LN(h + MHA); const_ctx / const_query: content-free learned tokens."""
    def __init__(s, b, ctx=("dem", "feo"), residual=False, const_ctx=False, const_query=False):
        super().__init__(); s.ctx, s.residual = ctx, residual
        s.iirs = None if const_query else iirs_enc(b)
        s.q0 = nn.Parameter(torch.randn(1, 256)*.02) if const_query else None
        s.k0 = nn.Parameter(torch.randn(1, len(ctx), 256)*.02) if const_ctx else None
        if not const_ctx:
            s.enc = nn.ModuleDict({k: ctx_enc() for k in ctx}); s.proj = nn.Linear(128, 256)
        s.att = nn.MultiheadAttention(256, 4, batch_first=True)
        s.ln = nn.LayerNorm(256) if residual else None
        s.lat = nn.Linear(256, Z); s.dec = Dec(b)
    def encode(s, x, d, f):
        n = len(x); h = s.q0.expand(n, -1) if s.q0 is not None else s.iirs(x)
        kv = s.k0.expand(n, -1, -1) if s.k0 is not None else torch.stack([s.proj(s.enc[k](dict(dem=d, feo=f)[k])) for k in s.ctx], 1)
        a, w = s.att(h[:, None], kv, kv, average_attn_weights=False); a = a[:, 0]
        return s.lat(s.ln(h + a) if s.residual else a), w[:, :, 0]        # weights: patch x head x token
    def forward(s, x, d, f): z, _ = s.encode(x, d, f); return s.dec(z), z


class TriadS(nn.Module):
    """TriadFormer-S: (i) context keys are spatial tokens (2 modalities x g*g), so the softmax is over many tokens;
    (ii) the spectral vector h is concatenated with the attention output before the latent layer, so spectral
    detail is not forced through the attention weights. Same 64-D latent and decoder as every other model."""
    def __init__(s, b, g=4):
        super().__init__(); s.iirs = iirs_enc(b); s.enc = nn.ModuleDict(dict(dem=CtxTok(g), feo=CtxTok(g)))
        s.att = nn.MultiheadAttention(256, 4, batch_first=True); s.ln = nn.LayerNorm(256)
        s.lat = nn.Linear(512, Z); s.dec = Dec(b)
    def encode(s, x, d, f):
        h = s.iirs(x); kv = torch.cat([s.enc["dem"](d), s.enc["feo"](f)], 1)
        a, w = s.att(h[:, None], kv, kv, average_attn_weights=False)
        return s.lat(torch.cat([h, s.ln(a[:, 0])], 1)), w[:, :, 0]             # weights: patch x head x token
    def forward(s, x, d, f): z, _ = s.encode(x, d, f); return s.dec(z), z


class LateMatchedS(nn.Module):
    """Non-attention control for TriadS: same encoders and spatial tokens; tokens are reduced, flattened and
    concatenated with the spectral vector, then an MLP. Width `hid` is set so the parameter count equals TriadS."""
    def __init__(s, b, g=4, hid=HID_S):
        super().__init__(); s.iirs = iirs_enc(b); s.enc = nn.ModuleDict(dict(dem=CtxTok(g), feo=CtxTok(g)))
        s.red, s.mix = nn.Linear(256, 16), nn.Linear(2*g*g*16, 256)
        s.mlp = nn.Sequential(nn.Linear(512, hid), nn.ReLU(), nn.Linear(hid, Z)); s.dec = Dec(b)
    def forward(s, x, d, f):
        t = s.red(torch.cat([s.enc["dem"](d), s.enc["feo"](f)], 1)).flatten(1)
        z = s.mlp(torch.cat([s.iirs(x), s.mix(t)], 1)); return s.dec(z), z


class Uni2D(nn.Module):
    def __init__(s, b): super().__init__(); s.iirs, s.lat, s.dec = iirs_enc(b), nn.Linear(256, Z), Dec(b)
    def forward(s, x, d, f): z = s.lat(s.iirs(x)); return s.dec(z), z


class Early(nn.Module):
    def __init__(s, b): super().__init__(); s.enc, s.lat, s.dec = iirs_enc(b+2), nn.Linear(256, Z), Dec(b)
    def forward(s, x, d, f): z = s.lat(s.enc(torch.cat([x, d, f], 1))); return s.dec(z), z


class Late(nn.Module):
    def __init__(s, b):
        super().__init__(); s.iirs, s.d, s.f, s.lat, s.dec = iirs_enc(b, 128), ctx_enc(64), ctx_enc(64), nn.Linear(256, Z), Dec(b)
    def forward(s, x, d, f): z = s.lat(torch.cat([s.iirs(x), s.d(d), s.f(f)], 1)); return s.dec(z), z


class LateMatched(nn.Module):
    """Non-attention fusion with TriadFormer's encoders and parameter count: the attention block (263,168 weights)
    and latent projection are replaced by a concatenation MLP of hidden width 336."""
    def __init__(s, b):
        super().__init__(); s.iirs, s.d, s.f, s.proj = iirs_enc(b), ctx_enc(), ctx_enc(), nn.Linear(128, 256)
        s.mlp = nn.Sequential(nn.Linear(768, 336), nn.ReLU(), nn.Linear(336, Z)); s.dec = Dec(b)
    def forward(s, x, d, f):
        z = s.mlp(torch.cat([s.iirs(x), s.proj(s.d(d)), s.proj(s.f(f))], 1)); return s.dec(z), z


class Uni3D(nn.Module):
    def __init__(s, b):
        super().__init__(); s.b, s.n = b, (b + 7)//8*8; D = s.n//8
        def bl(i, o): return nn.Sequential(nn.Conv3d(i, o, (7, 3, 3), padding=(3, 1, 1), bias=False), nn.BatchNorm3d(o), nn.ReLU(True), nn.MaxPool3d((2, 1, 1)))
        s.spec = nn.Sequential(bl(1, 16), bl(16, 32), bl(32, 64)); s.D = D
        s.spat = nn.Sequential(nn.Conv2d(64*D, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(True), nn.AdaptiveAvgPool2d(8), nn.Flatten())
        s.lat, s.fc = nn.Linear(256*64, Z), nn.Linear(Z, 256*64)
        s.up = nn.Sequential(nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.ReLU(True), nn.ConvTranspose2d(128, 64*D, 4, 4), nn.ReLU(True))
        s.out = nn.ConvTranspose3d(64, 1, (8, 3, 3), (8, 1, 1), (0, 1, 1))
    def forward(s, x, d, f):
        v = F.pad(x[:, None], (0, 0, 0, 0, 0, s.n - s.b), mode="replicate") if s.n > s.b else x[:, None]
        v = s.spec(v); z = s.lat(s.spat(v.flatten(1, 2)))
        y = s.up(s.fc(z).view(-1, 256, 8, 8)).view(-1, 64, s.D, 64, 64)
        return torch.sigmoid(s.out(y))[:, 0, :s.b], z


BUILD = dict(uni2d=Uni2D, uni3d=Uni3D, early=Early, late=Late, late_matched=LateMatched, triad=Triad,
             triad_res=lambda b: Triad(b, residual=True),
             triad_dem=lambda b: Triad(b, ctx=("dem",)), triad_feo=lambda b: Triad(b, ctx=("feo",)),
             res_dem=lambda b: Triad(b, ctx=("dem",), residual=True), res_feo=lambda b: Triad(b, ctx=("feo",), residual=True),
             triad_constctx=lambda b: Triad(b, const_ctx=True), res_constctx=lambda b: Triad(b, const_ctx=True, residual=True),
             triad_constq=lambda b: Triad(b, const_query=True),
             triad_s=lambda b: TriadS(b), late_matched_s=lambda b: LateMatchedS(b))


def build(name, bands): return BUILD[name](bands)
def n_params(m): return sum(p.numel() for p in m.parameters())


def macs(m, x, d, f):
    """Multiply-accumulates of convolution, linear and attention layers for one forward pass."""
    tot = [0]; hs = []
    def conv(l, i, o): tot[0] += o.numel()//o.shape[1]*l.weight.numel() if not l.transposed else i[0].numel()//i[0].shape[1]*l.weight.numel()
    def lin(l, i, o): tot[0] += o.numel()*l.in_features
    def mha(l, i, o):
        q, k = i[0], i[1]; E = l.embed_dim; nq, nk = q.shape[0]*q.shape[1], k.shape[0]*k.shape[1]
        tot[0] += nq*E*E + 2*nk*E*E + nq*E*E + 2*q.shape[0]*q.shape[1]*k.shape[1]*E
    for l in m.modules():
        if isinstance(l, (nn.Conv2d, nn.Conv3d, nn.ConvTranspose2d, nn.ConvTranspose3d)): hs.append(l.register_forward_hook(conv))
        elif isinstance(l, nn.MultiheadAttention): hs.append(l.register_forward_hook(mha))
        elif isinstance(l, nn.Linear) and type(l) is nn.Linear: hs.append(l.register_forward_hook(lin))
    m.eval()
    with torch.no_grad(): m(x, d, f)
    for h in hs: h.remove()
    return tot[0]
