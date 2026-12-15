import os
import sys
import numpy as np
import torch
import yaml
from data import Sequence

# python camera.py BASE_CKPT OUT_DIR [name ...] [quiet=NAME:SEQ ...]  -> OUT_DIR/<name>.yaml, the fixed camera profile of each
# dataset slot (default: every entry of the checkpoint's data.sets that is not null).
# thresholds: v9.23's fit from frame differences and event counts (an estimate; replace with independent measurements);
# refractory period: the checkpoint's sensor.refractory_period_s (a test value until verified for that camera);
# background: from a quiet recording of that camera at the same operating point (events per live pixel-second), else 0
# and marked missing. Freeze the profiles before decoder training; never fit them on a scored test sequence
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
out, args = sys.argv[2], sys.argv[3:]
quiet = dict(a.split("=", 1)[1].split(":", 1) for a in args if a.startswith("quiet="))
sets = list(ck["cfg"]["data"]["sets"])
names = [a for a in args if not a.startswith("quiet=")] or [k for k, v in ck["cfg"]["data"]["sets"].items() if v]
sd = ck["model"]
c = torch.linalg.solve(sd["c_zx"].double() + 1e-6 * torch.eye(2, dtype=torch.float64), sd["c_zd"].double().unsqueeze(-1))[..., 0]
ok = (sd["c_zd"].abs().sum(1) > 0) & (c > 0).all(-1)
c = c.clamp(0.02, 5.0)
r = (ck["cfg"].get("sensor") or {}).get("refractory_period_s", 0.0) or 0.0
os.makedirs(out, exist_ok=True)
for name in names:
    d = sets.index(name)
    C = c[d] if ok[d] else torch.stack([sd["log_c"][d].exp(), sd["log_c"][d].exp() * sd["log_r"][d].exp()]).double()
    rho = float(r.get(name, 0.0) if isinstance(r, dict) else r)
    nu, src = (0.0, 0.0), "missing: no quiet recording given; background set to 0"
    if name in quiet:
        s = Sequence(quiet[name])
        t, p = np.asarray(s.ev["t"]), np.asarray(s.ev["p"])
        H, W = s.frame(0).shape[1:] if len(s) else (int(s.ev["y"].max()) + 1, int(s.ev["x"].max()) + 1)
        live = H * W * (t[-1] - t[0]) - len(t) * rho
        nu = (float((p > 0).sum() / live), float((p < 0).sum() / live))
        src = f"measured: {len(t)} events of the quiet recording {quiet[name]}, per live pixel-second"
    prof = dict(camera=name, pos_thres=float(C[0]), neg_thres=float(C[1]), refractory_period_s=rho,
                background_on_hz=nu[0], background_off_hz=nu[1],
                source=dict(thresholds=("estimate: v9.23 fit from frame differences and event counts, " + sys.argv[1])
                            if ok[d] else "estimate: v9.23 initial value (slot never measured), " + sys.argv[1],
                            refractory="test value from sensor.refractory_period_s; verify inter-event intervals and "
                                       "timestamp resolution for this camera", background=src))
    yaml.safe_dump(prof, open(os.path.join(out, f"{name}.yaml"), "w"), sort_keys=False)
    print(f"{name}: C+ {prof['pos_thres']:.4f} C- {prof['neg_thres']:.4f} rho {rho:g} s background {nu[0]:.4g} / {nu[1]:.4g} Hz")
