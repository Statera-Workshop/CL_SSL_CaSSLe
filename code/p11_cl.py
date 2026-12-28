"""
Phase 11 W1 - continual learning (CL), S-train on FL36 object crops (36 classes, 32x32 RGB; ViT items 224x224) split into 6 tasks of 6
classes (class order = seed permutation). Light re-implementations of the core algorithm on one shared small network, no tuning.
Scenarios: TIL (task identity known at test time, the other classes are masked) and CIL (all 36 classes). Every job also trains the
plain sequential fine-tuning reference with the same seed, network, optimiser and epochs.
value = final average accuracy over the 6 tasks (TIL for si mas gem agem ogd gpm packnet hat; CIL for icarl derpp gdumb lucir podnet and
the prompt methods; cassle = kNN-20 accuracy over all classes of a Barlow-Twins encoder). Pass: value >= sequential reference + 0.01, and
last-10% <= 0.8 x first-10% of the loss curve AVERAGED OVER TASKS position by position (each task restarts high, so the raw concatenation
would be meaningless; fixed before the runs; the raw per-step loss is in raw_loss.json). Replay memory: 720 images.
"""
import argparse
import copy
import json
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import p2common as P

NT, NC = 6, 36
TIL = ("si", "mas", "gem", "agem", "ogd", "gpm", "packnet", "hat")
CIL = ("icarl", "derpp", "gdumb", "lucir", "podnet")
PROMPT = ("l2p", "dualprompt", "codaprompt")


class Net(nn.Module):                           # 4 conv + 1 fc, no biases and no affine norm: only `ws` and the head are trained
    def __init__(s, cos=0):
        super().__init__(); ch = [3, 64, 128, 256, 256]; s.ws = nn.ModuleList([nn.Conv2d(ch[i], ch[i + 1], 3, 1, 1, bias=False) for i in range(4)] + [nn.Linear(1024, 256, bias=False)]); s.head = nn.Linear(256, NC, bias=False); s.cos = cos
        if cos:
            s.px = nn.Parameter(torch.randn(NC, cos, 256)); s.eta = nn.Parameter(torch.tensor(10.))

    def feats(s, x, masks=None, ins=None, maps=None):
        for i, w in enumerate(s.ws):
            if i == 4:
                x = x.flatten(1)
            if ins is not None:
                ins.append(x)
            x = w(x)
            if i < 4:
                x = F.relu(F.group_norm(x, 8))
                x = F.max_pool2d(x, 2)
            else:
                x = F.layer_norm(x, (256,)) if s.cos else F.relu(F.layer_norm(x, (256,)))
            if masks is not None:
                x = x * (masks[i][None, :, None, None] if i < 4 else masks[i][None])
            if maps is not None:
                maps.append(x)
        return x

    def logits(s, f):
        if not s.cos:
            return s.head(f)
        c = torch.einsum("bd,ckd->bck", F.normalize(f, dim=1), F.normalize(s.px, dim=2)); return s.eta * ((c * (10 * c).softmax(2)).sum(2) if s.cos > 1 else c[..., 0])

    def forward(s, x, masks=None):
        return s.logits(s.feats(x, masks))


def masked(lg, cls):
    m = torch.full_like(lg, -1e9); m[:, cls] = 0; return lg + m


class Data:
    def __init__(s, seed, ntr, nte, size, dev):
        import vfm_knn as V
        c = P.P2_ROOT / "datasets" / f"p11_crops_{ntr}_{nte}.npz"
        if c.exists():
            z = np.load(c); xa, ya, xb, yb = [z[k] for k in ("xa", "ya", "xb", "yb")]
        else:
            xa, ya = V.crops("trainval", ntr); xb, yb = V.crops("test", nte); np.savez(c, xa=xa, ya=ya, xb=xb, yb=yb)
        f = lambda x: torch.cat([F.interpolate(torch.from_numpy(x[i:i + 512]).permute(0, 3, 1, 2).float().to(dev), size=(size, size), mode="area") for i in range(0, len(x), 512)]) / 127.5 - 1
        s.xa, s.xb = (f(xa), f(xb)) if size else (torch.from_numpy(xa), torch.from_numpy(xb)); s.ya, s.yb = torch.from_numpy(ya).long().to(dev), torch.from_numpy(yb).long().to(dev)
        o = np.random.RandomState(seed).permutation(NC); s.cls = [torch.tensor(sorted(o[i * 6:(i + 1) * 6].tolist()), device=dev) for i in range(NT)]
        s.tr = [torch.isin(s.ya, c).nonzero()[:, 0] for c in s.cls]; s.te = [torch.isin(s.yb, c).nonzero()[:, 0] for c in s.cls]


class Log:
    def __init__(s):
        s.t = []

    def new(s):
        s.t.append([])

    def add(s, v):
        s.t[-1].append(float(v))

    def curve(s):
        L = [np.interp(np.linspace(0, 1, 100), np.linspace(0, 1, len(t)), t) for t in s.t if len(t) > 1]; return np.mean(L, 0)


@torch.no_grad()
def evaluate(fwd, D, upto=NT):
    til, cil = [], []; seen = torch.cat(D.cls[:upto])
    for t in range(upto):
        lg = torch.cat([fwd(D.xb[i], t) for i in D.te[t].split(512)]); y = D.yb[D.te[t]]
        til.append((masked(lg, D.cls[t]).argmax(1) == y).float().mean().item()); cil.append((masked(lg, seen).argmax(1) == y).float().mean().item())
    return til, cil


def flat(ps):
    return torch.cat([p.grad.flatten() if p.grad is not None else torch.zeros_like(p).flatten() for p in ps])


def setg(ps, g):
    i = 0
    for p in ps:
        p.grad = g[i:i + p.numel()].view_as(p).clone(); i += p.numel()


def nnqp(G, g, m=0.):                           # GEM dual: min 1/2 v'GG'v + (Gg)'v, v >= 0 (coordinate descent)
    A = (G @ G.T).double().cpu().numpy() + 1e-6 * np.eye(len(G)); b = (G @ g).double().cpu().numpy(); v = np.zeros(len(G))
    for _ in range(200):
        for i in range(len(v)):
            v[i] = max(m, v[i] - (A[i] @ v + b[i]) / A[i, i])
    return g + G.T @ torch.tensor(v, dtype=g.dtype, device=g.device)


def train(method, D, a, dev, log, ex):
    """returns (til, cil) accuracies per task after the last task + accuracy right after learning each task"""
    torch.manual_seed(P.SEED); g = torch.Generator().manual_seed(P.SEED); cos = {"lucir": 1, "podnet": 3}.get(method, 0); m = Net(cos).to(dev); ws = [w.weight for w in m.ws]; cil_loss = method in CIL or method == "ft_cil"
    lr = .03 if cos else .05; bx, by, bz, bt, seen = [], [], [], [], 0; imp = [torch.zeros_like(p) for p in ws]; ref = [p.detach().clone() for p in ws]; basis = None; Ms = [None] * 5; owner = [torch.full_like(w, -1, dtype=torch.long) for w in ws]; E = [nn.Parameter(torch.randn(NT, c, device=dev)) for c in (64, 128, 256, 256, 256)]
    cum = [torch.zeros(c, device=dev) for c in (64, 128, 256, 256, 256)]; hard = []; old = None; ex_x, ex_y = {}, {}; after = []; lam = {"si": 1., "mas": 1.}.get(method, 0)
    epochs = a.epochs
    if method == "gdumb":                       # greedy class-balanced memory, one training run on the memory at the end
        idx = torch.cat([torch.cat([(D.ya[D.tr[t]] == c).nonzero()[:, 0][:720 // NC] for c in D.cls[t]]).to(dev) * 0 + D.tr[t][torch.cat([(D.ya[D.tr[t]] == c).nonzero()[:, 0][:720 // NC] for c in D.cls[t]])] for t in range(NT)]); opt = torch.optim.SGD(m.parameters(), lr, .9, weight_decay=1e-4); log.new(); E_ = a.epochs * 6
        for e in range(E_):
            for pg in opt.param_groups:
                pg["lr"] = lr * .5 * (1 + math.cos(math.pi * e / E_))
            for b in idx[torch.randperm(len(idx), generator=g).to(dev)].split(32):
                l = F.cross_entropy(m(D.xa[b]), D.ya[b]); opt.zero_grad(); l.backward(); opt.step(); log.add(l.item())
        r = evaluate(lambda x, t: m(x), D); return r[0], r[1], r[0]

    def fwd_eval(x, t):
        if method == "hat":
            return m(x, hard[t])
        if method == "packnet":
            sv = [w.data.clone() for w in ws]
            for w, o in zip(ws, owner):
                w.data *= ((o <= t) & (o >= 0)).float()
            y = m(x)
            for w, v in zip(ws, sv):
                w.data.copy_(v)
            return y
        if method == "icarl" and ex_x:
            f = F.normalize(m.feats(x), dim=1); mu = torch.full((NC, 256), 0., device=dev)
            for c, v in ex_x.items():
                mu[c] = F.normalize(F.normalize(m.feats(v), dim=1).mean(0), dim=0)
            return f @ mu.T
        return m(x)
    for t in range(NT):
        cls = D.cls[t]; seen_c = torch.cat(D.cls[:t + 1]); prev_c = torch.cat(D.cls[:t]) if t else None; log.new(); idx = D.tr[t]; X, Y = D.xa[idx], D.ya[idx]; mom = 0. if method in ("gem", "agem", "ogd", "gpm", "si", "ft_til", "mas", "hat", "packnet") else .9
        ps = ws + ([m.head.weight] if not cos else [m.px, m.eta]) + (E if method == "hat" else []); opt = torch.optim.SGD(ps, lr * (2 if mom == 0 else .4), mom); path = [torch.zeros_like(p) for p in ws]; p0 = [p.detach().clone() for p in ws]
        if ex_x and method in ("icarl", "lucir", "podnet"):
            X = torch.cat([X] + list(ex_x.values())); Y = torch.cat([Y] + [torch.full((len(v),), c, device=dev) for c, v in ex_x.items()])
        if method == "packnet" and t:           # start the free weights from small random values
            for w, o in zip(ws, owner):
                w.data[o < 0] = torch.randn_like(w.data[o < 0]) * w.data.std() * .5
        free = [(o < 0) for o in owner]; phases = [(epochs, 0)] if method != "packnet" else [(epochs, 0), (max(1, epochs // 3), 1)]
        for ep, ph in phases:
            if ph:                              # PackNet: keep the largest 1/(remaining tasks) of the free weights, prune the rest, retrain
                for k, (w, o) in enumerate(zip(ws, owner)):
                    n = max(1, int(free[k].sum().item() / (NT - t))); v = w.data.abs().masked_fill(~free[k], -1).flatten(); keep = v.topk(n)[1]; o.view(-1)[keep] = t; w.data[(o < 0)] = 0
            nb = math.ceil(len(X) / 64)
            for e in range(ep):
                for bi, b in enumerate(torch.randperm(len(X), generator=g).to(dev).split(64)):
                    x, y = X[b], Y[b]; masks = None
                    if method == "hat":
                        sm = 400.; sc = 1 / sm + (sm - 1 / sm) * bi / max(1, nb - 1); masks = [torch.sigmoid(sc * q[t]) for q in E]
                    if method == "icarl":
                        lg = m(x); q = F.one_hot(y, NC).float()
                        if old is not None:
                            with torch.no_grad():
                                q[:, prev_c] = torch.sigmoid(old(x))[:, prev_c]
                        l = F.binary_cross_entropy_with_logits(lg[:, seen_c], q[:, seen_c]) * 6
                    elif method in ("lucir", "podnet"):
                        mp = []; f = m.feats(x, maps=mp); lg = m.logits(f); l = F.cross_entropy(masked(lg, seen_c), y)
                        if old is not None:
                            with torch.no_grad():
                                op = []; fo = old.feats(x, maps=op)
                            r = math.sqrt(len(prev_c) / 6)
                            if method == "lucir":
                                l = l + 5 * r * (1 - F.cosine_similarity(f, fo)).mean(); isold = torch.isin(y, prev_c)
                                if isold.any():   # margin ranking between the true old class and the top-2 new classes
                                    s_ = lg[isold] / m.eta; l = l + F.relu(.5 - s_.gather(1, y[isold][:, None]) + s_[:, cls].topk(2)[0]).mean()
                            else:
                                pod = 0.
                                for u, v in zip(mp[:4], op[:4]):
                                    for d in (2, 3):
                                        pod = pod + (F.normalize(u.pow(2).sum(d).flatten(1), dim=1) - F.normalize(v.pow(2).sum(d).flatten(1), dim=1)).norm(dim=1).mean() / 8
                                l = l + r * (3 * pod + (1 - F.cosine_similarity(f, fo)).mean())
                    elif cil_loss:
                        lg = m(x); l = F.cross_entropy(masked(lg, seen_c), y)
                        if method == "derpp" and bx:
                            BX, BY, BZ = torch.stack(bx), torch.stack(by), torch.stack(bz); i, j = torch.randint(len(BX), (64,), generator=g).to(dev), torch.randint(len(BX), (64,), generator=g).to(dev); l = l + .2 * F.mse_loss(m(BX[i]), BZ[i]) + .5 * F.cross_entropy(masked(m(BX[j]), seen_c), BY[j])
                    else:
                        lg = m(x, masks); l = F.cross_entropy(masked(lg, cls), y)
                        if method == "hat":
                            n = sum((q * (1 - c)).sum() for q, c in zip(masks, cum)); l = l + .75 * n / sum((1 - c).sum() for c in cum).clamp(min=1)
                    opt.zero_grad(); l.backward(); gn = [w.grad.clone() for w in ws] if method == "si" else None
                    if method in ("si", "mas") and t and not a.prox:
                        for w, i_, r_ in zip(ws, imp, ref):
                            w.grad += (2 * lam * i_ * (w.data - r_)).clamp(-1, 1)
                    elif method in ("gem", "agem") and t:
                        g0 = flat(ps); Gs = []
                        if method == "gem":
                            for k in range(t):
                                opt.zero_grad(); F.cross_entropy(masked(m(bx[k]), D.cls[k]), by[k]).backward(); Gs.append(flat(ps))
                            G = torch.stack(Gs); g1 = nnqp(G, g0) if (G @ g0 < 0).any() else g0
                        else:
                            k = int(torch.randint(t, (1,), generator=g)); i = torch.randint(len(bx[k]), (64,), generator=g).to(dev); opt.zero_grad(); F.cross_entropy(masked(m(bx[k][i]), D.cls[k]), by[k][i]).backward(); r = flat(ps); d = g0 @ r; g1 = g0 - d / (r @ r).clamp(min=1e-12) * r if d < 0 else g0
                        setg(ps, g1)
                    elif method == "ogd" and basis is not None:
                        g0 = flat(ws); setg(ws, g0 - basis @ (basis.T @ g0))
                    elif method == "gpm" and t:
                        for w, M in zip(ws, Ms):
                            q = w.grad.flatten(1); w.grad = (q - q @ M @ M.T).view_as(w)
                    elif method == "packnet":
                        for w, o, fr in zip(ws, owner, free):
                            w.grad *= (fr if not ph else (o == t)).float()
                    elif method == "hat":
                        for k, w in enumerate(ws):    # block gradients between units used by earlier tasks
                            pre = torch.ones(3, device=dev) if k == 0 else (cum[k - 1] if k < 4 else cum[3].repeat_interleave(4)); c = torch.minimum(cum[k][:, None], pre[None]); w.grad *= (1 - c).view(*c.shape, *([1, 1] if k < 4 else []))
                        for q in E:
                            u = q.data[t]; q.grad[t] *= (sm / sc * (torch.cosh((sc * u).clamp(-50, 50)) + 1) / (torch.cosh(u) + 1)).clamp(max=1e4); q.grad[t].clamp_(-1, 1)
                    if method != "hat":
                        nn.utils.clip_grad_norm_(ps, 5.)
                    pv = [w.detach().clone() for w in ws] if method == "si" else None; opt.step(); log.add(l.item())
                    if a.prox and method in ("si", "mas") and t:   # same quadratic penalty, implicit (proximal) step: stable for any importance
                        for w, i_, r_ in zip(ws, imp, ref):
                            k_ = 2 * lam * i_ * opt.param_groups[0]["lr"]; w.data = (w.data + k_ * r_) / (1 + k_)
                    if method == "si":
                        for k, w in enumerate(ws):
                            path[k] -= gn[k] * (w.detach() - pv[k])
                    if method == "derpp":       # reservoir with stored logits
                        for i in range(len(x)):
                            seen += 1
                            if len(bx) < 720:
                                bx.append(x[i]); by.append(y[i]); bz.append(lg[i].detach())
                            else:
                                j = int(torch.randint(seen, (1,), generator=g))
                                if j < 720:
                                    bx[j], by[j], bz[j] = x[i], y[i], lg[i].detach()
        # ---- end of task
        pick = idx[torch.randperm(len(idx), generator=g).to(dev)]
        if method == "si":
            for k, w in enumerate(ws):
                imp[k] += F.relu(path[k] / ((w.detach() - p0[k]) ** 2 + 1e-3))
        if method == "mas":
            for b in pick[:512].split(1 if len(pick) < 64 else 4):
                m.zero_grad(); m(D.xa[b])[:, cls].pow(2).sum(1).mean().backward()
                for k, w in enumerate(ws):
                    imp[k] += w.grad.abs() * len(b) / 512
        ref = [p.detach().clone() for p in ws]
        if method in ("gem", "agem"):
            bx.append(D.xa[pick[:120]]); by.append(D.ya[pick[:120]])
        if method == "ogd" and t < NT - 1:
            V = []
            for i in pick[:a.ogd]:
                m.zero_grad(); m(D.xa[i:i + 1])[0, D.ya[i]].backward(); V.append(flat(ws))
            V = torch.stack(V, 1); V = V if basis is None else V - basis @ (basis.T @ V); basis = torch.linalg.qr(V)[0] if basis is None else torch.cat([basis, torch.linalg.qr(V)[0]], 1)
        if method == "gpm" and t < NT - 1:
            ins = []
            with torch.no_grad():
                m.feats(D.xa[pick[:128]], ins=ins)
                for k, z in enumerate(ins):
                    R = (F.unfold(z, 3, padding=1).transpose(0, 1).flatten(1) if k < 4 else z.T); R = R[:, torch.randperm(R.shape[1], generator=g)[:8000].to(dev)]; tot = (R ** 2).sum(); Rh = R if Ms[k] is None else R - Ms[k] @ (Ms[k].T @ R); U, S_, _ = torch.linalg.svd(Rh @ Rh.T); have = tot - (Rh ** 2).sum(); r = int(((have + S_.cumsum(0)) / tot < .95 + .005 * t).sum().item()) + 1
                    Ms[k] = U[:, :r] if Ms[k] is None else torch.linalg.qr(torch.cat([Ms[k], U[:, :r]], 1)[:, :R.shape[0]])[0]
            ex["gpm_rank"] = [M.shape[1] for M in Ms]
        if method == "hat":
            h = [(q.data[t] > 0).float() for q in E]; hard.append(h); cum = [torch.maximum(c, v) for c, v in zip(cum, h)]; ex["hat_capacity_used"] = [round(c.mean().item(), 2) for c in cum]
        if method in ("icarl", "lucir", "podnet"):
            q = 720 // len(seen_c); ex_x = {c: v[:q] for c, v in ex_x.items()}
            with torch.no_grad():
                for c in cls.tolist():          # herding
                    z = D.xa[idx[D.ya[idx] == c]]; f = F.normalize(m.feats(z), dim=1); mu = f.mean(0); s_ = torch.zeros_like(mu); used = torch.zeros(len(z), dtype=torch.bool, device=dev); o = []
                    for k in range(min(q, len(z))):
                        d = (mu - (s_ + f) / (k + 1)).norm(dim=1).masked_fill(used, 1e9); j = int(d.argmin()); used[j] = True; s_ = s_ + f[j]; o.append(j)
                    ex_x[c] = z[o]
            old = copy.deepcopy(m).eval()
        r = evaluate(fwd_eval, D, t + 1); after.append(r[0][t] if not cil_loss else r[1][t]); print(method, "task", t, "TIL", [round(v, 3) for v in r[0]], "CIL", round(float(np.mean(r[1])), 3), flush=True)
    return r[0], r[1], after


# ------------------------------------------------------------------------------------------------ prompts on a frozen ViT
class PromptViT(nn.Module):
    def __init__(s, kind, vit):
        super().__init__(); s.kind, s.v = kind, vit; d = vit.embed_dim; s.nh = vit.blocks[0].attn.num_heads; s.head = nn.Linear(d, NC); u = lambda *q: nn.Parameter(torch.rand(*q) * .02 - .01)
        if kind == "l2p":
            s.pool, s.key = u(10, 5, d), u(10, d)
        elif kind == "dualprompt":
            s.gp, s.ep, s.key = u(2, 2, 5, d), u(NT, 3, 2, 5, d), u(NT, d)
        elif kind == "codaprompt":
            s.cp, s.key, s.att = u(60, 5, 2, 4, d), nn.Parameter(torch.randn(60, d) * .02), nn.Parameter(torch.ones(60, d))

    def tokens(s, x):
        v = s.v; x = v.patch_embed(x); x = x.flatten(1, 2) if x.dim() == 4 else x; x = torch.cat([v.cls_token.expand(len(x), -1, -1), x], 1); return v.pos_drop(x + v.pos_embed)

    def block(s, b, x, pre=None):
        h = b.norm1(x); B, N, C = h.shape; A = b.attn; q, k, v = A.qkv(h).reshape(B, N, 3, s.nh, C // s.nh).permute(2, 0, 3, 1, 4)
        if pre is not None:
            r = lambda p: p.reshape(B, -1, s.nh, C // s.nh).transpose(1, 2); k, v = torch.cat([r(pre[:, 0]), k], 2), torch.cat([r(pre[:, 1]), v], 2)
        x = x + A.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, C)); return x + b.mlp(b.norm2(x))

    @torch.no_grad()
    def query(s, x):
        x = s.tokens(x)
        for b in s.v.blocks:
            x = s.block(b, x)
        return s.v.norm(x)[:, 0].float().clone()      # clone: a view would keep all 197 tokens of every batch in memory

    def forward(s, x, q, t=None):               # t = task id while training (dualprompt), None = select by key
        aux = 0.; pre = {}; qn = F.normalize(q, dim=1); x = s.tokens(x); L = 0
        if s.kind == "l2p":
            sim = qn @ F.normalize(s.key, dim=1).T; v, i = sim.topk(4, 1); aux = .5 * (1 - v).mean(); p = s.pool[i].flatten(1, 2); L = p.shape[1]; x = torch.cat([x[:, :1], p + 0, x[:, 1:]], 1)
        elif s.kind == "dualprompt":
            sim = qn @ F.normalize(s.key, dim=1).T; i = sim.argmax(1) if t is None else torch.full((len(x),), t, device=x.device); aux = (1 - sim.gather(1, i[:, None])).mean() if t is not None else 0.
            for l in range(2):
                pre[l] = s.gp[l][None].expand(len(x), -1, -1, -1)
            for l in range(3):
                pre[2 + l] = s.ep[i, l]
        elif s.kind == "codaprompt":
            n = 60 if t is None else 10 * (t + 1); n = min(n, 10 * (s.nt if t is None else t + 1)); f = lambda p: torch.cat([p[:n - 10].detach(), p[n - 10:n]]) if s.training else p[:n]
            K, A_, C = f(s.key), f(s.att), f(s.cp); al = torch.einsum("bkd,kd->bk", F.normalize(q[:, None] * A_[None], dim=2), F.normalize(K, dim=1)); pp = torch.einsum("bk,klijd->blijd", al, C)
            for l in range(5):
                pre[l] = pp[:, l]
            o = lambda z: ((z @ z.T - torch.eye(n, device=z.device)) ** 2).mean(); aux = .1 * (o(F.normalize(K, dim=1)) + o(F.normalize(A_, dim=1)) + o(F.normalize(C.flatten(1), dim=1))) if s.training else 0.
        for l, b in enumerate(s.v.blocks):
            x = s.block(b, x, pre.get(l))
        x = s.v.norm(x); return s.head(x[:, 1:1 + L].mean(1) if L else x[:, 0]), aux
    nt = 1


def prompts(kind, D, a, dev, log, ex, job):
    import timm
    vit = None; vit = timm.create_model(a.vit, pretrained=not a.no_pretrain, num_classes=0).to(dev).eval(); [p.requires_grad_(False) for p in vit.parameters()]; ex.update(vit=a.vit, timm=timm.__version__); amp = lambda: torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda")
    cfg = timm.data.resolve_data_config({}, model=vit); mean, std = [torch.tensor(cfg[k], device=dev).view(1, 3, 1, 1) for k in ("mean", "std")]
    im = lambda X, i: (F.interpolate(X[i.cpu()].to(dev).permute(0, 3, 1, 2).float() / 255, size=(224, 224), mode="bilinear") - mean) / std
    torch.manual_seed(P.SEED); m = PromptViT(kind, vit).to(dev); ALL = lambda X: torch.cat([m.query(im(X, i)).float() for i in torch.arange(len(X)).split(64)])
    with amp():
        qa, qb = ALL(D.xa), ALL(D.xb)

    def lin(mask):                              # frozen features, linear head trained task by task (mask: only the current classes compete)
        torch.manual_seed(P.SEED); h = nn.Linear(qa.shape[1], NC).to(dev); o = torch.optim.Adam(h.parameters(), 5e-3)
        for t in range(NT):
            for _ in range(a.pepochs):
                for b in D.tr[t][torch.randperm(len(D.tr[t]), device=dev)].split(32):
                    l = h(qa[b]); l = F.cross_entropy(masked(l, D.cls[t]) if mask else l, D.ya[b]); o.zero_grad(); l.backward(); o.step()
        return float(np.mean([(h(qb[D.te[t]]).argmax(1) == D.yb[D.te[t]]).float().mean().item() for t in range(NT)]))
    refv = lin(False); ex.update(ref_seq_linear=refv, ref_seq_linear_masked=lin(True)); g = torch.Generator().manual_seed(P.SEED)
    for t in range(NT):
        m.train(); m.v.eval(); m.nt = t + 1; log.new(); o = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], a.plr)
        if kind == "dualprompt" and t:
            m.ep.data[t] = m.ep.data[t - 1]
        for _ in range(a.pepochs):
            for b in D.tr[t][torch.randperm(len(D.tr[t]), generator=g).to(dev)].split(32):
                with amp():
                    l, aux = m(im(D.xa, b), qa[b], t)
                l = F.cross_entropy(masked(l.float(), D.cls[t]), D.ya[b]) + aux; o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); o.step(); log.add(l.item())
        print(kind, "task", t, round(l.item(), 3), flush=True)
    m.eval(); r = []; tl = []
    with torch.no_grad(), amp():
        for t in range(NT):
            lg = torch.cat([m(im(D.xb, i), qb[i])[0].float() for i in D.te[t].split(64)]); y = D.yb[D.te[t]]; r.append((lg.argmax(1) == y).float().mean().item()); tl.append((masked(lg, D.cls[t]).argmax(1) == y).float().mean().item())
    torch.save({k: v for k, v in m.state_dict().items() if not k.startswith("v.")}, job.dir / "model.pth"); return tl, r, refv


# ------------------------------------------------------------------------------------------------ CaSSLe (Barlow Twins)
def aug(x, g):
    B = len(x); s = torch.rand(B, device=x.device, generator=g) * .5 + .5; c = (torch.rand(B, 2, device=x.device, generator=g) * 2 - 1) * (1 - s)[:, None]; th = torch.zeros(B, 2, 3, device=x.device); th[:, 0, 0] = th[:, 1, 1] = s; th[:, :, 2] = c
    x = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), align_corners=False, padding_mode="border"); r = lambda lo, hi: torch.rand(B, 1, 1, 1, device=x.device, generator=g) * (hi - lo) + lo; return x * r(.6, 1.4) + r(-.3, .3) + torch.randn(x.shape, device=x.device, generator=g) * .05


def cassle(D, a, dev, log):
    def bt(u, v):
        n = lambda z: (z - z.mean(0)) / (z.std(0) + 1e-4); C = n(u).T @ n(v) / len(u); d = torch.diagonal(C); return ((1 - d) ** 2).sum() + .005 * ((C ** 2).sum() - (d ** 2).sum())
    out = {}
    for dist in (0, 1):
        torch.manual_seed(P.SEED); g = torch.Generator(dev).manual_seed(P.SEED); m = Net().to(dev); pj = nn.Sequential(nn.Linear(256, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Linear(512, 256)).to(dev); old = None
        for t in range(NT):
            pr = nn.Sequential(nn.Linear(256, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Linear(512, 256)).to(dev); o = torch.optim.Adam([*m.parameters(), *pj.parameters(), *pr.parameters()], 1e-3)
            if dist:
                log.new()
            for _ in range(a.epochs * 3):
                for b in D.tr[t][torch.randperm(len(D.tr[t]), device=dev, generator=g)].split(256):
                    if len(b) < 8:
                        continue
                    x1, x2 = aug(D.xa[b], g), aug(D.xa[b], g); z1, z2 = pj(m.feats(x1)), pj(m.feats(x2)); l = bt(z1, z2)
                    if dist and old is not None:
                        with torch.no_grad():
                            o1, o2 = old[1](old[0].feats(x1)), old[1](old[0].feats(x2))
                        l = l + .5 * (bt(pr(z1), o1) + bt(pr(z2), o2))
                    o.zero_grad(); l.backward(); o.step()
                    if dist:
                        log.add(l.item())
            old = (copy.deepcopy(m).eval(), copy.deepcopy(pj).eval())
        import vfm_knn as V
        with torch.no_grad():
            f = lambda X: F.normalize(torch.cat([m.feats(x) for x in X.split(512)]), dim=1); out[dist] = V.knn(f(D.xa), D.ya, f(D.xb), D.yb)
    return out[1], out[0], m


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True, choices=TIL + CIL + PROMPT + ("cassle",)); ap.add_argument("--name", required=True); ap.add_argument("--epochs", type=int, default=15); ap.add_argument("--ntr", type=int, default=14400); ap.add_argument("--nte", type=int, default=3600)
    ap.add_argument("--ogd", type=int, default=60); ap.add_argument("--vit", default="vit_base_patch16_224.augreg_in21k"); ap.add_argument("--pepochs", type=int, default=2); ap.add_argument("--plr", type=float, default=2e-3); ap.add_argument("--prox", type=int, default=0, help="1 = implicit step for the SI/MAS penalty"); ap.add_argument("--no-pretrain", action="store_true"); a = ap.parse_args()

    def body(job):
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); D = Data(P.SEED, a.ntr, a.nte, 0 if a.model in PROMPT else 32, dev); log, ex = Log(), {}; t0 = time.time(); scen = "TIL" if a.model in TIL else "CIL"
        if a.model in PROMPT:
            try:
                import timm; timm.create_model(a.vit, pretrained=not a.no_pretrain, num_classes=0)
            except Exception as e:              # noqa: BLE001
                job.extra(error=f"{type(e).__name__}: {str(e)[:300]}"); job.finish(None, "blocked", "download_or_load"); return
            til, cil, refv = prompts(a.model, D, a, dev, log, ex, job); val = float(np.mean(cil)); ex.update(til=til, cil=cil)
        elif a.model == "cassle":
            val, refv, m = cassle(D, a, dev, log); scen = "SSL kNN20"
        else:
            til, cil, af = train(a.model, D, a, dev, log, ex); rt, rc, ra = train("ft_til" if a.model in TIL else "ft_cil", D, a, dev, Log(), {}); val, refv = (np.mean(til), np.mean(rt)) if a.model in TIL else (np.mean(cil), np.mean(rc)); fin = til if a.model in TIL else cil; rfin = rt if a.model in TIL else rc
            ex.update(til=til, cil=cil, forgetting=float(np.mean([x - y for x, y in zip(af[:-1], fin[:-1])])), ref_forgetting=float(np.mean([x - y for x, y in zip(ra[:-1], rfin[:-1])])))
        for i, v in enumerate(log.curve()):
            job.log_step(i, 0, v)
        json.dump(log.t, open(job.dir / "raw_loss.json", "w")); job.res["criteria"]["metric_min"] = round(float(refv) + .01, 4); job.res["baseline"] = float(refv)
        job.extra(**ex, prox=a.prox, scenario=scen, ref_sequential=float(refv), epochs=a.epochs if a.model not in PROMPT else a.pepochs, loss_curve="mean over tasks, 100 positions", light_reimplementation=True, seed=P.SEED, train_min=round((time.time() - t0) / 60, 1)); job.finish(float(val))
    P.run_guarded(lambda: P.Job(a.name, "CL", "S-train", "avg_acc_6tasks", criteria={"loss_drop": .8, "metric_min": 0.}), body)
