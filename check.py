import numpy as np
import torch
from losses import event_loss, quiet_loss
from model import EPS_T, passage_r, passages
from physics import Camera

# v10 numerical checks (CPU, no data): python check.py. Test values C+ = C- = 0.20, rho = 123 us; no camera calibration
torch.manual_seed(0)
T, P0 = 0.05, dict(pos_thres=0.2, neg_thres=0.2, refractory_period_s=123e-6)
prof = lambda **k: P0 | dict(background_on_hz=0.0, background_off_hz=0.0) | k
flat = lambda S, n=1: torch.zeros(S + 1, n)
ramp = lambda S, a, b, n=1: torch.linspace(a, b, S + 1, dtype=torch.float64)[:, None].expand(S + 1, n).contiguous()
pas = lambda *ps: [torch.tensor([[p[i] for p in ps]], dtype=torch.float64) for i in range(4)]
ok = lambda e, want, tol=1e-9: len(e["t"]) == len(want) and all(abs(t - w) < tol and p == q for t, p, (w, q) in zip(e["t"], e["p"], want))
done = []

# 1. symmetric triangular pulses of +-0.30: 5 widths x 4 onsets x 2 signs x 2 base grids -> one ordered pair each
n = 0
for w in (0.5e-3, 1e-3, 2e-3, 3.125e-3, 5e-3):
    for on in (3.7e-3, 11.0e-3, 24.4e-3, 40.1e-3):
        for sg in (1, -1):
            for S in (128, 256):
                e = Camera(prof(), 1).run(flat(S), pas((0.3 * sg, on / T, (on + w / 2) / T, (on + w) / T), (0, .1, .2, .3)), 0, T, 1)
                n += ok(e, [(on + w / 3, sg), (on + w, -sg)])
assert n == 80, n
done.append(f"pulses: {n}/80 ordered pairs, ON at w/3 after arrival, OFF at departure")

# 2. ramps of +-1.0 over 100 ms in two gaps -> five crossings at 20, 40, 60, 80, 100 ms
for sg in (1, -1):
    cam = Camera(prof(), 1)
    e = [cam.run(ramp(128, 0, 0.5 * sg), None, 0, T, 1), cam.run(ramp(128, 0.5 * sg, sg), None, T, 2 * T, 1)]
    e = {k: np.concatenate([x[k] for x in e]) for k in "tp"}
    assert ok(e, [(k * 0.02, sg) for k in range(1, 6)]), e
done.append("ramps: five crossings at 20, 40, 60, 80, 100 ms in each direction")

# 3. flat, subthreshold pulse, reference across gaps, exact boundary
assert len(Camera(prof(), 1).run(flat(128), None, 0, T, 1)["t"]) == 0
assert len(Camera(prof(), 1).run(flat(128), pas((0.15, .2, .3, .4), (0, .1, .2, .3)), 0, T, 1)["t"]) == 0
cam = Camera(prof(), 1)
e = [cam.run(ramp(128, 0, 0.15), None, 0, T, 1), cam.run(ramp(128, 0.15, 0.3), None, T, 2 * T, 1)]
assert len(e[0]["t"]) == 0 and ok(e[1], [(T + T / 3, 1)]), e
cam = Camera(prof(), 1)
e = [cam.run(ramp(128, 0, 0.2), None, 0, T, 1), cam.run(ramp(128, 0.2, 0.2), None, T, 2 * T, 1)]
assert ok(e[0], [(T, 1)]) and len(e[1]["t"]) == 0, e
done.append("flat, subthreshold pulse, reference carried across gaps, boundary crossing counted once")

# 4. refractory: two crossings 36 us apart -> the second dropped, yet the reference advances (two OFFs on the way down)
a, m, b = 0.4, 0.4 + 80e-6 / T, 0.9
e = Camera(prof(), 1).run(flat(128), pas((0.45, a, m, b), (0, .1, .2, .3)), 0, T, 1)
want = [((a + (m - a) * 0.2 / 0.45) * T, 1), ((b - (b - m) * 0.2 / 0.45) * T, -1), (b * T, -1)]
assert ok(e, want), e
done.append("refractory: suppressed crossing still advances the reference")

# 5. unequal thresholds C+ 0.2, C- 0.3
e = Camera(prof(neg_thres=0.3), 1).run(flat(128), pas((0.3, .2, .3, .4), (0, .5, .6, .7)), 0, T, 1)
assert ok(e, [((0.2 + 0.1 * 2 / 3) * T, 1)]), e
e = Camera(prof(neg_thres=0.3), 1).run(flat(128), pas((-0.45, .2, .3, .4), (0, .5, .6, .7)), 0, T, 1)
assert ok(e, [((0.2 + 0.1 * 2 / 3) * T, -1), ((0.3 + 0.1 * 0.35 / 0.45) * T, 1)]), e
done.append("unequal thresholds C+ 0.2, C- 0.3: +0.30 pulse gives one ON; -0.45 pulse gives OFF at -0.30, ON at -0.10")

# 6. random overlapping passages on random base paths: linear between merged knots; crossings, chunks and the dead time
#    match a scalar float64 reference that walks the same knots
N, S, G = 300, 128, 3
Ls = [torch.cumsum(torch.randn(S + 1, N) * 0.03, 0) + g * 0.0 for g in range(G)]
for g in range(1, G):
    Ls[g] += Ls[g - 1][-1] - Ls[g][0]
Ps = [[q.double() for q in passages(torch.randn(N, 2, 4) * torch.tensor([0.4, 2, 2, 2]))] for _ in range(G)]
u = torch.linspace(0, 1, 20001, dtype=torch.float64)
A, a, m, b = Ps[0]
dense = Ls[0].double().T.numpy()
dense = np.stack([np.interp(u.numpy(), np.linspace(0, 1, S + 1), dense[i]) for i in range(N)]) + passage_r(u.expand(N, -1), A, a, m, b).numpy()
k = torch.cat([torch.linspace(0, 1, S + 1, dtype=torch.float64).expand(N, -1), a, m, b], 1).sort(1).values
kv = np.stack([np.interp(k[i].numpy(), np.linspace(0, 1, S + 1), Ls[0].double().T[i].numpy()) for i in range(N)]) + passage_r(k, A, a, m, b).numpy()
lin = np.stack([np.interp(u.numpy(), k[i].numpy(), kv[i]) for i in range(N)])
assert np.abs(lin - dense).max() < 1e-12, np.abs(lin - dense).max()


def reference(Ls, Ps, rho):
    out = []
    for i in range(N):
        R, last, ev = None, -np.inf, []
        for g in range(G):
            A, a, m, b = (q[i].numpy() for q in Ps[g])
            kn = np.sort(np.r_[np.linspace(0, 1, S + 1), a, m, b])
            U = np.interp(kn, np.linspace(0, 1, S + 1), Ls[g][:, i].double().numpy())
            U += sum(A[j] * np.clip(np.minimum((kn - a[j]) / max(m[j] - a[j], 1e-6), (b[j] - kn) / max(b[j] - m[j], 1e-6)), 0, 1) for j in range(2))
            R = U[0] if R is None else R
            for s in range(len(kn) - 1):
                for sg, C in ((1, 0.2), (-1, 0.2)):
                    while sg * (U[s + 1] - R) / C + 1e-9 >= 1:
                        R += sg * C
                        t = (g + min(kn[s] + (kn[s + 1] - kn[s]) * (R - U[s]) / (U[s + 1] - U[s]), kn[s + 1])) * T
                        if t - last >= rho:
                            ev.append((t, i, sg))
                            last = t
        out += ev
    return sorted(out)


for rho in (0.0, 123e-6):
    cam = Camera(prof(refractory_period_s=rho), N, chunk=64)
    got = [cam.run(Ls[g], [q.float() for q in Ps[g]], g * T, (g + 1) * T, N) for g in range(G)]
    got = sorted((t, x, p) for e in got for t, x, p in zip(e["t"], e["x"], e["p"]))
    ref = reference(Ls, Ps, rho)
    assert len(got) == len(ref) and all(abs(g[0] - r[0]) < 1e-9 and g[1:] == r[1:] for g, r in zip(got, ref)), (len(got), len(ref))
done.append(f"random passages: U linear between merged knots (max dev < 1e-12); {len(ref)} events match the scalar reference")

# 7. passage geometry: ordered knots, zero correction at both frames
for sc in (2, 3):
    A, a, m, b = passages(torch.randn(10000, 2, 4) * sc)
    r = passage_r(torch.tensor([0.0, 1.0]).expand(10000, -1), A, a, m, b)
    assert bool(((0 <= a) & (a <= m) & (m <= b) & (b <= 1)).all()) and bool((r == 0).all())
    assert sc == 3 or bool(((0 < a) & (a < m) & (m < b) & (b < 1)).all())
tiny = 100 * (((m - a) < EPS_T) | ((b - m) < EPS_T)).float().mean().item()
done.append(f"10,000 random passage sets: ordered knots, r = 0 at both frames; coincident knots 0% at logit scale 2, "
            f"{tiny:.2f}% at scale 3 (FP32)")

# 8. background: Poisson counts, no contrast events, reference untouched, dead time respected
cam = Camera(prof(background_on_hz=40.0, background_off_hz=60.0, refractory_period_s=0.0), 2000, seed=3)
e = [cam.run(flat(128, 2000), None, g * T, (g + 1) * T, 2000) for g in range(4)]
on, off = sum(int((x["p"] > 0).sum()) for x in e), sum(int((x["p"] < 0).sum()) for x in e)
assert abs(on - 16000) < 3 * 16000 ** 0.5 and abs(off - 24000) < 3 * 24000 ** 0.5 and all((x["s"] == 1).all() for x in e)
assert bool((cam.R == 0).all())
cam = Camera(prof(background_on_hz=400.0, background_off_hz=600.0), 500, seed=4)
e = cam.run(flat(128, 500), None, 0, 1.0, 500)
o = np.lexsort((e["t"], e["x"]))
same = e["x"][o][1:] == e["x"][o][:-1]
assert (np.diff(e["t"][o])[same] >= 123e-6).all()
done.append(f"background: {on} ON / {off} OFF vs 16000 / 24000 expected, reference unmoved, dead time kept")

# 9. one ramp in gaps of 20, 50 and 30 ms = the same ramp in one 100 ms gap
cam1, cam2 = Camera(prof(), 1), Camera(prof(), 1)
one = cam1.run(ramp(256, 0, 1.3), None, 0, 0.1, 1)
cuts, parts = (0, 0.02, 0.07, 0.1), []
for t0, t1 in zip(cuts[:-1], cuts[1:]):
    parts.append(cam2.run(torch.linspace(1.3 * t0 / 0.1, 1.3 * t1 / 0.1, 129, dtype=torch.float64)[:, None], None, t0, t1, 1))
split = np.concatenate([x["t"] for x in parts])
assert len(split) == len(one["t"]) == 6 and np.abs(split - one["t"]).max() < 1e-9
done.append("gaps of 20, 50, 30 ms give the same crossings as one 100 ms gap")

# 10. losses: zero for a signal and its own exact events; positive with wrong passages; gradients reach the parameters
B, G, S, N = 1, 5, 128, 64
L = torch.cumsum(torch.randn(B, G, S + 1, N) * 0.02, 2)
for g in range(1, G):
    L[:, g] += L[:, g - 1, -1:] - L[:, g, :1]
ta = torch.arange(G + 1, dtype=torch.float64)[None] * T
cam, ev = Camera(prof(refractory_period_s=0.0), N), []
for g in range(G):
    e = cam.run(L[0, g], None, g * T, (g + 1) * T, N)
    ev.append(np.stack([np.full(len(e["t"]), g), e["x"], (e["t"] - g * T) / T, e["p"]], 1))
ev = np.concatenate(ev)
ev = ev[np.lexsort((ev[:, 2], ev[:, 0], ev[:, 1]))]
evt = (torch.zeros(len(ev), dtype=torch.long), torch.tensor(ev[:, 1]).long(), torch.tensor(ev[:, 0]).long(),
       torch.tensor(ev[:, 2]).float(), torch.tensor(ev[:, 3]).long())
Cb = torch.tensor([[0.2, 0.2]])
raw = torch.zeros(B, G, N, 2, 4, requires_grad=True)
zero = lambda: [q.view(B, G, N, 2) for q in passages(raw)]
le, share, _ = event_loss(L, zero(), evt, Cb, 1.0)
lq, nq = quiet_loss(L, zero(), evt, ta, Cb, 1e-9, N, 1.0, torch.Generator().manual_seed(0))
assert le.item() < 1e-6 and lq.item() < 1e-6, (le.item(), lq.item())
raw2 = (torch.randn(B, G, N, 2, 4) * torch.tensor([0.5, 1, 1, 1])).requires_grad_(True)
P = [q.view(B, G, N, 2) for q in passages(raw2)]
le2 = event_loss(L, P, evt, Cb, 1.0)[0]
lq2 = quiet_loss(L, P, evt, ta, Cb, 5e-4, N, 1.0, torch.Generator().manual_seed(0))[0]
(le2 + lq2).backward()
assert le2.item() > 1e-3 and lq2.item() > 1e-3 and torch.isfinite(raw2.grad).all() and raw2.grad[..., 0].abs().sum() > 0
done.append(f"losses: event {le.item():.1e} / quiet {lq.item():.1e} on the signal's own events ({len(ev)} events, "
            f"{100 * float(share):.0f}% usable); {le2.item():.3f} / {lq2.item():.3f} with random passages, gradients finite")

print("\n".join(f"ok  {d}" for d in done))
