"""Train the NN bot's MLP from collected (feature, teacher-label) shards and export weights JSON for build_bot.py.

  python tools/nn/train.py --data DIR [DIR ...] --val DIR --hidden 96 48 --epochs 40 --out W.json [--init W.pt]

Needs torch + numpy (training only; the shipped bot has a pure-Python forward pass). Uses CUDA when there is one
(the whole dataset is moved to the GPU once, so an epoch over ~10 M rows takes seconds). Validation is ALWAYS by track:
--val is a directory of shards collected on tracks that appear nowhere in --data. The model standardises its inputs
and outputs internally; export folds both back into the first/last layer so the bot can use the raw features.
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn


def load_dirs(dirs, kinds=None):
    Xs, Ys, tr, kd, meta = [], [], [], [], []
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(os.path.expanduser(d), "*.npz"))):
            z = np.load(f)
            if kinds and str(z["kind"][0]) not in kinds:
                continue
            Xs.append(z["X"])
            Ys.append(z["Y"])
            tr.append(z["track"])
            kd.append(z["kind"])
            meta.append(z["M"])
    return (np.concatenate(Xs), np.concatenate(Ys), np.concatenate(tr), np.concatenate(kd), np.concatenate(meta))


class Net(nn.Module):
    def __init__(self, n_in, hidden, n_out=3):
        super().__init__()
        dims = [n_in] + list(hidden)
        self.layers = nn.ModuleList([nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:])])
        self.out = nn.Linear(dims[-1], n_out)
        self.skip = nn.Linear(n_in, n_out, bias=False)      # linear path from the standardised inputs to the outputs
        nn.init.zeros_(self.skip.weight)
        self.register_buffer("xm", torch.zeros(n_in))
        self.register_buffer("xs", torch.ones(n_in))
        self.register_buffer("ym", torch.zeros(n_out))
        self.register_buffer("ys", torch.ones(n_out))

    def forward(self, x):
        z = (x - self.xm) / self.xs
        h = z
        for l in self.layers:
            h = torch.tanh(l(h))
        return self.out(h) + self.skip(z)        # standardised outputs

    def predict(self, x):
        return self(x) * self.ys + self.ym


def export_json(net, path, note=""):
    """Fold the input/output standardisation into the first/last layer; one row per neuron.
    The output layer's rows are [hidden-2 weights..., raw-input skip weights...] (see bot_template._forward)."""
    with torch.no_grad():
        Ws = [l.weight.double().clone() for l in net.layers]
        bs = [l.bias.double().clone() for l in net.layers]
        xm, xs, ym, ys = net.xm.double(), net.xs.double(), net.ym.double(), net.ys.double()
        W3, b3, A = net.out.weight.double(), net.out.bias.double(), net.skip.weight.double()
        W1 = Ws[0] / xs[None, :]
        b1 = bs[0] - (W1 * xm[None, :]).sum(1)
        A2 = A * ys[:, None] / xs[None, :]
        W3f = torch.cat([W3 * ys[:, None], A2], dim=1)
        b3f = ym + ys * b3 - (A2 * xm[None, :]).sum(1)
    assert len(Ws) == 2, "bot_template._forward is written for exactly two hidden layers"
    def rnd(t):    # 7 significant digits is far below the sim's own noise and keeps the file ~3x smaller
        return [[float("%.7g" % v) for v in row] for row in t.tolist()] if t.dim() == 2 else [float("%.7g" % v) for v in t.tolist()]
    d = {"w1": rnd(W1), "b1": rnd(b1), "w2": rnd(Ws[1]), "b2": rnd(bs[1]),
         "w3": rnd(W3f), "b3": rnd(b3f), "meta": {"note": note}}
    json.dump(d, open(path, "w"), separators=(",", ":"))


def r2(pred, y):
    return 1 - ((pred - y) ** 2).sum(0) / (((y - y.mean(0)) ** 2).sum(0) + 1e-9)


def evaluate(net, X, Y, bs=65536):
    net.eval()
    P = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            P.append(net.predict(X[i:i + bs]))
    P = torch.cat(P)
    mse = ((P - Y) ** 2).mean(0)
    return mse, r2(P, Y), P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--val", nargs="+", required=True)
    ap.add_argument("--kinds", nargs="*", default=None)
    ap.add_argument("--hidden", nargs="+", type=int, default=[96, 48])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-5)
    ap.add_argument("--init", default=None, help="warm-start from a .pt written by a previous run")
    ap.add_argument("--out", required=True, help="weights JSON; a .pt checkpoint is written next to it")
    ap.add_argument("--loss-w", nargs=3, type=float, default=[1.0, 1.0, 1.0])
    ap.add_argument("--trouble-w", type=float, default=2.0, help="extra weight for sliding / off-asphalt rows")
    ap.add_argument("--under-brake", type=float, default=1.0, help="loss multiplier when the brake is under-predicted")
    ap.add_argument("--over-throttle", type=float, default=1.0, help="loss multiplier when the throttle is over-predicted")
    ap.add_argument("--subsample", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    t0 = time.time()
    X, Y, tr, kd, _ = load_dirs(a.data, a.kinds)
    Xv, Yv, trv, kdv, _ = load_dirs(a.val)
    assert not (set(np.unique(tr)) & set(np.unique(trv))), "validation tracks must not appear in the training data"
    if a.subsample < 1.0:
        keep = np.random.rand(len(X)) < a.subsample
        X, Y, tr, kd = X[keep], Y[keep], tr[keep], kd[keep]
    print("train %s rows from %d tracks | val %s rows from %d tracks | load %.0fs" % (
        len(X), len(np.unique(tr)), len(Xv), len(np.unique(trv)), time.time() - t0), flush=True)
    kinds, counts = np.unique(kd, return_counts=True)
    print("  kinds:", dict(zip(kinds.tolist(), counts.tolist())), flush=True)

    dev = torch.device(a.device)
    X, Y, Xv, Yv = (torch.from_numpy(v).to(dev) for v in (X, Y, Xv, Yv))
    n_in = X.shape[1]
    net = Net(n_in, a.hidden).to(dev)
    if a.init:
        ck = torch.load(a.init, map_location=dev)
        net.load_state_dict(ck["state"])
        print("warm start from", a.init, flush=True)
    else:
        net.xm.copy_(X.mean(0))
        net.xs.copy_(X.std(0).clamp_min(0.1))
        net.ym.copy_(Y.mean(0))
        net.ys.copy_(Y.std(0).clamp_min(0.05))
    lw = torch.tensor(a.loss_w, device=dev)
    # rows in trouble (sliding, off the asphalt) are rare but decide whether a car recovers: weight them up
    rw = 1.0 + a.trouble_w * (((X[:, 6] > 0.5) | (X[:, 8] > 0.3)).float())      # (device tensor)
    print("  trouble rows: %.2f%%" % (100 * float((rw > 1).float().mean())), flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    steps = a.epochs * ((len(X) + a.batch - 1) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1, final_div_factor=100)
    Yn = (Y - net.ym) / net.ys
    best, best_state = 1e9, None
    for ep in range(a.epochs):
        net.train()
        perm = torch.randperm(len(X), device=dev)
        tot = torch.zeros((), device=dev)
        for i in range(0, len(X), a.batch):
            idx = perm[i:i + a.batch]
            pred = net(X[idx])
            r = pred - Yn[idx]
            asym = torch.ones_like(r)
            asym[:, 2] = torch.where(r[:, 2] < 0, torch.full_like(r[:, 2], a.under_brake), torch.ones_like(r[:, 2]))
            asym[:, 1] = torch.where(r[:, 1] > 0, torch.full_like(r[:, 1], a.over_throttle), torch.ones_like(r[:, 1]))
            loss = ((r ** 2) * lw * asym * rw[idx, None]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.detach() * len(idx)
        tot = float(tot)
        mse, rr, _ = evaluate(net, Xv, Yv)
        vscore = float((mse / net.ys ** 2 * lw).mean())
        if vscore < best:
            best = vscore
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        if ep % 4 == 3 or ep == a.epochs - 1:
            print("ep %2d  train %.4f  val(norm) %.4f  mse %s  R2 %s  [%.0fs]" % (
                ep, tot / len(X), vscore, np.round(mse.cpu().numpy(), 5), np.round(rr.cpu().numpy(), 3), time.time() - t0), flush=True)
    net.load_state_dict(best_state)
    net.cpu()
    Xv, Yv = Xv.cpu(), Yv.cpu()
    mse, rr, P = evaluate(net, Xv, Yv)
    print("best val: mse %s R2 %s" % (np.round(mse.cpu().numpy(), 5), np.round(rr.cpu().numpy(), 3)))
    for k in np.unique(kdv):
        m = torch.from_numpy(kdv == k)
        print("   val %-10s n=%-7d R2 %s  mse %s" % (k, int(m.sum()), np.round(r2(P[m], Yv[m]).cpu().numpy(), 3), np.round(((P[m] - Yv[m]) ** 2).mean(0).cpu().numpy(), 5)))
    base = os.path.splitext(a.out)[0]
    torch.save({"state": net.state_dict(), "hidden": a.hidden, "n_in": n_in}, base + ".pt")
    export_json(net, a.out, a.note)
    print("wrote", a.out, "and", base + ".pt")


if __name__ == "__main__":
    main()
