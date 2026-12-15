import torch
import torch.nn.functional as F
from model import passage_r


def at(L, P, b, g, pix, u):
    # U = L + r at gap times u of (clip b, gap g, pixel pix): L (B, G, S + 1, N) on the uniform grid, P = (A, a, m, bb), each
    # (B, G, N, 2); index tensors and u of one shape
    S = L.shape[2] - 1
    k = (u * S).floor().clamp(0, S - 1).long()
    w = u - k / S
    l0, l1 = L[b, g, k, pix], L[b, g, k + 1, pix]
    return l0 + w * S * (l1 - l0) + passage_r(u[..., None], *(q[b, g, pix] for q in P))[..., 0]


def event_errors(L, P, ev, C):
    # consecutive real events at a pixel: the signal moves one threshold from the previous event's level in the current
    # event's direction, e = p (U(t_i) - U(t_i-1)) / C_p - 1. Events of the warm-up gap (g = 0) only serve as predecessors
    # (their U without gradient); a pixel's first event in the clip has no known reference.
    # -> e for every event but the first (index i - 1), and which of them are usable (scored, with a predecessor)
    b, pix, g, u, p = ev
    U = at(L, P, b, g, pix, u)
    use = (b[1:] == b[:-1]) & (pix[1:] == pix[:-1]) & (g[1:] >= 1)
    prev = torch.where(g[:-1] >= 1, U[:-1], U[:-1].detach())
    Cp = torch.where(p[1:] > 0, C[b[1:], 0], C[b[1:], 1])
    return p[1:] * (U[1:] - prev) / Cp - 1, use


def event_loss(L, P, ev, C, delta):
    # Huber of the usable errors -> loss (0 without any), share of the scored events with a usable predecessor, count
    e, use = event_errors(L, P, ev, C)
    g = ev[2]
    share = use.sum() / (g >= 1).sum().clamp(min=1)
    e = e[use]
    if not len(e):
        return L.sum() * 0 + sum(q.sum() for q in P) * 0, share, 0
    return F.huber_loss(e, torch.zeros_like(e), delta=delta), share, len(e)


def event_times(ev, ta):
    # absolute event times (s, float64) of a clip batch: ta (B, G + 1) the clip's frame times
    b, _, g, u, _ = ev
    return ta[b, g] + u.double() * (ta[b, g + 1] - ta[b, g])


def conflicts(ev, ta, rho):
    # timing conflicts: share of the scored same-pixel event pairs that are closer than the camera's dead time (rho per
    # clip, s), which the readout could not produce
    b, pix, g, _, _ = ev
    use = (b[1:] == b[:-1]) & (pix[1:] == pix[:-1]) & (g[1:] >= 1)
    t = event_times(ev, ta)
    close = use & (t[1:] - t[:-1] < rho[b[1:]])
    return close.sum() / use.sum().clamp(min=1)


def quiet_loss(L, P, ev, ta, C, guard, npix, delta, gen):
    # between events the signal stays inside the threshold band around the previous event's level:
    # h = [D / C_+ - 1]_+ + [-D / C_- - 1]_+, D = U(s) - U(t_prev), at the worst point of each live interval: the knots of the
    # scored gaps (grid and passage breakpoints) and the interval ends moved in by the guard (which also covers the dead
    # time); the tail after the last event counts. A pixel with no event in the clip adds [(max U - min U) / (C_+ + C_-) - 1]_+.
    # Huber on each, averaged. npix random pixels per clip; ta (B, G + 1): the clip's frame times (s, float64)
    # -> loss, number of terms
    B, G, S1, N = L.shape
    dev = L.device
    b, pix, g, u, _ = ev
    qp = torch.stack([torch.randperm(N, generator=gen, device=dev)[:npix] for _ in range(B)]).flatten()
    Q = len(qp) // B
    qb = torch.arange(B, device=dev).repeat_interleave(Q)
    sel = torch.full((B, N), -1, dtype=torch.long, device=dev)
    sel[qb, qp] = torch.arange(B * Q, device=dev)
    dt = ta[:, 1:] - ta[:, :-1]
    eq = sel[b, pix]
    m = eq >= 0
    eb, ep, eg, eu, eq = b[m], pix[m], g[m], u[m], eq[m]
    te = ta[eb, eg] + eu.double() * dt[eb, eg]
    key = eq.double() * 1e3 + te
    o = key.argsort()
    eb, ep, eg, eu, eq, te, key = (v[o] for v in (eb, ep, eg, eu, eq, te, key))
    Ue = at(L, P, eb, eg, ep, eu)
    Ue = torch.where(eg >= 1, Ue, Ue.detach())

    uk = torch.cat([torch.linspace(0, 1, S1, device=dev).expand(B * Q, G - 1, S1)] + [x[qb, 1:, qp] for x in P[1:]], -1)
    gk = torch.arange(1, G, device=dev)[None, :, None].expand_as(uk)
    kq = torch.arange(B * Q, device=dev)[:, None, None].expand_as(uk)
    tp = torch.cat([te + guard, te - guard])
    pq = torch.cat([eq, eq])
    gp = (tp[:, None] >= ta[qb[pq]]).sum(1) - 1
    inside = (gp >= 1) & (gp <= G - 1)
    tp, pq, gp = tp[inside], pq[inside], gp[inside]
    up = ((tp - ta[qb[pq], gp]) / dt[qb[pq], gp]).float()
    q_all = torch.cat([kq.flatten(), pq])
    g_all = torch.cat([gk.flatten(), gp])
    u_all = torch.cat([uk.flatten(), up])
    t_all = torch.cat([ta[qb[kq.flatten()], gk.flatten()] + uk.flatten().double() * dt[qb[kq.flatten()], gk.flatten()], tp])
    U = at(L, P, qb[q_all], g_all, qp[q_all], u_all)

    terms = []
    if len(key):
        i = torch.searchsorted(key, q_all.double() * 1e3 + t_all, right=True) - 1
        ic, inext = i.clamp(min=0), (i + 1).clamp(max=len(key) - 1)
        has_next = (i + 1 < len(key)) & (eq[inext] == q_all)
        t_next = torch.where(has_next, te[inext], torch.full_like(te[inext], float("inf")))
        live = (i >= 0) & (eq[ic] == q_all) & (t_all - te[ic] >= guard - 1e-9) & (t_next - t_all >= guard - 1e-9)
        D = (U - Ue[ic])[live]
        Cq = C[qb[q_all[live]]]
        h = F.relu(D / Cq[:, 0] - 1) + F.relu(-D / Cq[:, 1] - 1)
        worst = h.new_zeros(len(key)).scatter_reduce(0, ic[live], h, reduce="amax", include_self=False)
        seen = torch.zeros(len(key), dtype=torch.bool, device=dev)
        seen[ic[live]] = True
        terms.append(worst[seen])
    silent = torch.ones(B * Q, dtype=torch.bool, device=dev)
    silent[eq] = False
    ks = silent[q_all]
    if ks.any():
        qs = q_all[ks]
        hi = U.new_full((B * Q,), -float("inf")).scatter_reduce(0, qs, U[ks], reduce="amax", include_self=True)
        lo = U.new_full((B * Q,), float("inf")).scatter_reduce(0, qs, U[ks], reduce="amin", include_self=True)
        Cs = C[qb[silent]]
        terms.append(F.relu((hi[silent] - lo[silent]) / (Cs[:, 0] + Cs[:, 1]) - 1))
    v = torch.cat(terms) if terms else U.new_zeros(0)
    if not len(v):
        return U.sum() * 0 + sum(q.sum() for q in P) * 0, 0
    return F.huber_loss(v, torch.zeros_like(v), delta=delta), len(v)
