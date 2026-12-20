import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# official V-JEPA 2.1 ViT-B checkpoint, distilled from ViT-G (the hub file in facebookresearch/vjepa2 points its downloads
# to localhost). v9.11: ViT-B/16 (87M, 768 channels, 12 blocks) instead of ViT-L/16 (305M, 1024, 24)
VJEPA21_URL = "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt"
LEVJEPA_ID = "galilai-group/LeVJEPA-VideoMix-Large"
C_RANGE = (0.5, 2.0)  # |L1 - L0| of the pixels that measure the thresholds: above the frame noise, below the sensor's speed limit
KAPPA0 = 0.01  # events per threshold of path change at z = 0 (v9.3: the gain of the only event rule)
VIS = 3  # visibility V(tau) = sigmoid(cubic in tau)


def luminance(img, gamma=2.2):
    # RGB in [0,1] -> linear luminance (event pixels respond to linear light)
    y = 0.299 * img[:, 0:1] + 0.587 * img[:, 1:2] + 0.114 * img[:, 2:3]
    return y.clamp(0, 1) ** gamma


def _coords(flow):
    _, _, H, W = flow.shape
    gy, gx = torch.meshgrid(torch.arange(H, device=flow.device, dtype=flow.dtype),
                            torch.arange(W, device=flow.device, dtype=flow.dtype), indexing="ij")
    return gx + flow[:, 0], gy + flow[:, 1]


def _sample(x, px, py):
    H, W = x.shape[-2:]
    grid = torch.stack([2 * px / (W - 1) - 1, 2 * py / (H - 1) - 1], -1)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)


def warp(x, flow):
    # backward warp: out(p) = x(p + flow(p))
    return _sample(x, *_coords(flow))


def fourier(v, n=16):
    f = torch.exp(torch.linspace(0, math.log(100), n // 2, device=v.device))
    a = v.float()[..., None] * f
    return torch.cat([a.sin(), a.cos()], -1)


class LayerNorm2d(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 7, padding=3, groups=c)
        self.norm = LayerNorm2d(c)
        self.mlp = nn.Sequential(nn.Conv2d(c, 4 * c, 1), nn.GELU(), nn.Conv2d(4 * c, c, 1))
        self.scale = nn.Parameter(torch.full((1, c, 1, 1), 1e-2))

    def forward(self, x):
        return x + self.scale * self.mlp(self.norm(self.dw(x)))


class UNet(nn.Module):
    def __init__(self, cin, cout, width, depth):
        super().__init__()
        ch = [width * 2 ** i for i in range(len(depth))]
        self.stem = nn.Conv2d(cin, ch[0], 3, padding=1)
        self.enc = nn.ModuleList(nn.Sequential(*[Block(c) for _ in range(n)]) for c, n in zip(ch, depth))
        self.down = nn.ModuleList(nn.Sequential(LayerNorm2d(a), nn.Conv2d(a, b, 2, stride=2)) for a, b in zip(ch, ch[1:]))
        self.up = nn.ModuleList(nn.Conv2d(b, a, 1) for a, b in zip(ch, ch[1:]))
        self.dec = nn.ModuleList(nn.Sequential(nn.Conv2d(2 * a, a, 1), Block(a)) for a in ch[:-1])
        self.head = nn.Sequential(LayerNorm2d(ch[0]), nn.Conv2d(ch[0], cout, 3, padding=1))

    def forward(self, x):
        x, skips = self.stem(x), []
        for i, blk in enumerate(self.enc):
            x = blk(x)
            if i < len(self.down):
                skips.append(x)
                x = self.down[i](x)
        for i in reversed(range(len(skips))):
            x = F.interpolate(self.up[i](x), scale_factor=2, mode="bilinear", align_corners=False)
            x = self.dec[i](torch.cat([x, skips[i]], 1))
        return self.head(x)


def merge_lora(sd, own):
    # a LoRA update (y = W x + b + B (A x), v9.11-v9.23) merged into the weight it adapts: W + B A. own: the model's state
    # (the pretrained W; checkpoints did not store the frozen backbone)
    for k in [k for k in sd if k.endswith(".lora_A")]:
        w = k[:-len(".lora_A")] + ".weight"
        sd[w] = own[w] + sd[k[:-1] + "B"].to(own[w]) @ sd[k].to(own[w])
    return {k: v for k, v in sd.items() if ".lora_" not in k}


class Backbone(nn.Module):
    # pretrained video encoder, built and loaded with the authors' own code; v9.3: fine-tuned whole (v9.11-v9.23: frozen,
    # LoRA on the attention of its last 8 blocks). "none" is a trainable per-frame patch embedding (no world knowledge)
    def __init__(self, kind, dim):
        super().__init__()
        self.kind = kind
        if kind == "vjepa2_1":
            self.net, _ = torch.hub.load("facebookresearch/vjepa2", "vjepa2_1_vit_base_384", pretrained=False)
            sd = torch.hub.load_state_dict_from_url(VJEPA21_URL, map_location="cpu")["ema_encoder"]
            self.net.load_state_dict({k.replace("module.", "").replace("backbone.", ""): v for k, v in sd.items()})
            self.tubelet, self.dim = 2, self.net.embed_dim
            # what the video path never uses (the image-only patch embedding, the norms of the intermediate block outputs
            # but the last): no gradient, so DDP finds no unused parameters
            last = f"norms_block.{len(self.net.norms_block) - 1}."
            for n, q in self.net.named_parameters():
                q.requires_grad_(not (n.startswith(("img_mod_embed", "patch_embed_img.", "norms_block.")) and not n.startswith(last)))
        elif kind == "levjepa":
            from transformers import AutoModel
            self.net = AutoModel.from_pretrained(LEVJEPA_ID, trust_remote_code=True)
            self.tubelet, self.dim = self.net.config.tubelet_size, self.net.config.embed_dim
        else:
            self.net, self.tubelet, self.dim = nn.Conv2d(3, dim, 16, stride=16), 1, dim
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1), persistent=False)

    def train(self, mode=True):
        # the pretrained encoder keeps its evaluation behaviour (no drop path): fine-tuning changes its weights only
        super().train(mode)
        if self.kind != "none":
            self.net.eval()
        return self

    def forward(self, clip):
        # (B,T,3,H,W) in [0,1] -> tokens (B, T/tubelet, H/16, W/16, D)
        B, T, _, H, W = clip.shape
        if self.kind == "none":
            return self.net(clip.flatten(0, 1)).view(B, T, self.dim, H // 16, W // 16).permute(0, 1, 3, 4, 2)
        x = (clip.transpose(1, 2) - self.mean) / self.std
        tok = self.net(x) if self.kind == "vjepa2_1" else self.net(pixel_values=x).last_hidden_state[:, 1:]
        return tok.reshape(B, T // self.tubelet, H // 16, W // 16, self.dim)


class Student(nn.Module):
    # the image side: the video backbone on the context frames in one pass + conv head: the time slots stacked on channels,
    # ConvNeXt blocks on the token grid, then 16 / patch cells per token side. No position code and no attention: any image
    # size. I0, I1 at full resolution through a conv encoder join on the code grid, then 2 more blocks there: the pixel
    # detail the 16 px tokens lack. Its last layer starts at 0 (the branch starts as no change)
    def __init__(self, backbone, dim, depth, patch=16, context=4, width=64):
        super().__init__()
        self.up = 16 // patch  # path-code cells per backbone token side (patch 8: 2 x 2 per 16 x 16 token)
        self.backbone = Backbone(backbone, dim)
        slots = 2 * context // self.backbone.tubelet
        self.inp = nn.Conv2d(slots * self.backbone.dim, dim, 1)
        self.time = nn.Linear(16 * (slots + 1), dim)  # slot times and gap length, one vector per sample
        self.blocks = nn.Sequential(*[Block(dim) for _ in range(depth)])
        self.out = nn.Sequential(LayerNorm2d(dim), nn.Conv2d(dim, dim * self.up ** 2, 1), nn.PixelShuffle(self.up))
        self.pix = EventEncoder(6, dim, width, int(math.log2(patch)), 1)
        nn.init.zeros_(self.pix.net[-1].weight)
        nn.init.zeros_(self.pix.net[-1].bias)
        self.fine = nn.Sequential(Block(dim), Block(dim))

    def forward(self, ctx, ctx_tau, dt):
        # ctx: the frames up to I0 and from I1 on, at the gap's own stride (the video at this frame rate without the frames
        # inside the gap); ctx_tau: their times in gap units. v9.3: one pass over all of them (v9.23: each side alone)
        B, T = ctx.shape[:2]
        tok = self.backbone(ctx)  # (B, slots, h, w, D) in time order
        tt = ctx_tau.reshape(B, -1, self.backbone.tubelet).mean(-1)  # (B, slots)
        x = self.inp(tok.permute(0, 1, 4, 2, 3).flatten(1, 2))
        x = x + self.time(torch.cat([fourier(tt).flatten(1), fourier(dt.reshape(B).log())], -1))[..., None, None]
        return self.fine(self.out(self.blocks(x)) + self.pix(ctx[:, T // 2 - 1:T // 2 + 1].flatten(1, 2)))


class EventEncoder(nn.Module):
    # conv encoder to the code grid (patch = 2 ** levels px): the image side's pixel branch on I0, I1; depth blocks per level,
    # max(2, depth) at the end (the name is from v5-v9.23, where the note writer used it on the gap's events too)
    def __init__(self, cin, z_dim, width, levels=4, depth=1):
        super().__init__()
        ch = [width, 2 * width, 4 * width, 4 * width, 4 * width][:levels + 1]
        layers = [nn.Conv2d(cin, ch[0], 3, padding=1)]
        for a, b in zip(ch, ch[1:]):
            layers += [Block(a) for _ in range(depth)] + [LayerNorm2d(a), nn.Conv2d(a, b, 2, stride=2)]
        self.net = nn.Sequential(*layers, *[Block(ch[-1]) for _ in range(max(2, depth))], LayerNorm2d(ch[-1]),
                                 nn.Conv2d(ch[-1], z_dim, 1))

    def forward(self, x):
        return self.net(x)



class Decoder(nn.Module):
    # frames + code z (the image side's F) -> per-pixel path coefficients; every coefficient is gated by z, so
    # z = 0 gives exactly the path with no motion (a cross-fade of the two frames) and the decoder cannot ignore the code
    def __init__(self, cin, z_dim, cout, width, depth):
        super().__init__()
        self.feat = UNet(cin, width, width, depth)
        self.gate = nn.Conv2d(z_dim, width, 1, bias=False)
        self.head = nn.Conv2d(width, cout, 1, bias=False)
        nn.init.zeros_(self.head.weight)

    def forward(self, x, z):
        g = self.gate(F.interpolate(z, size=x.shape[-2:], mode="bilinear", align_corners=False))
        return self.head(self.feat(x) * g)


class EvTween(nn.Module):
    def __init__(self, width=64, depth=(4, 4, 12, 8), K=2, z_dim=128, flow_scale=32.0, gamma=1.0, eps=0.01, c_init=0.25,
                 r_init=1.0, backbone="vjepa2_1", pred_dim=384, pred_depth=8, amp=True, gammas=None, nu=0.1, patch=8,
                 context=4):
        super().__init__()
        self.K, self.flow_scale, self.gamma, self.eps, self.amp = K, flow_scale, gamma, eps, amp
        assert patch in (4, 8, 16), "model.patch: 4, 8 or 16 px"
        self.patch = patch  # path code cell size (px): one z per patch x patch pixels
        self.mult = max(16, 2 ** (len(depth) - 1))  # frames padded to the backbone's 16 px tokens and the UNet's levels
        # v9.3: the decoder gets the image side's F alone (no note). Outputs: flows a, b (2K each), visibility (VIS + 1),
        # event gain kappa (ON / OFF x rise / fall), background nu (ON / OFF)
        self.decoder = Decoder(6, z_dim, 4 * K + VIS + 1 + 6, width, depth)
        self.student = Student(backbone, pred_dim, pred_depth, patch, context, width)
        self.to_z = nn.Conv2d(pred_dim, z_dim, 1)
        # one sensor and one brightness mapping per dataset (cameras differ), picked by the dataset id of each sample.
        # Thresholds: measured from frame change vs real ON / OFF counts (c_init, r_init until then), not learned
        n = len(gammas or [gamma])
        self.register_buffer("log_c", torch.full((n,), math.log(c_init)))  # ON threshold
        self.register_buffer("log_r", torch.full((n,), math.log(r_init)))  # C_off / C_on
        assert nu > 0, "model.nu: background rate at z = 0, > 0"
        self.nu0 = nu  # background events per pixel per second at z = 0 (the decoder scales it per pixel and polarity)
        self.w_rgb = nn.Parameter(torch.tensor([[0.299, 0.587, 0.114]]).log().repeat(n, 1))  # RGB weights (softmax), learned
        self.register_buffer("gammas", torch.tensor(gammas or [gamma], dtype=torch.float32), persistent=False)  # from config
        self.register_buffer("c_zx", torch.zeros(n, 2, 2))  # running moment equations of the threshold fit per dataset
        self.register_buffer("c_zd", torch.zeros(n, 2))     # (0 = not measured yet)

    @property
    def c(self):
        return self.log_c.exp()

    @property
    def r(self):
        return self.log_r.exp()

    def bright(self, img, ds=None, cfa=None):
        # linear brightness the event pixels see: per dataset, learned RGB weights then PNG value^gamma;
        # under a Bayer filter (cfa: 2x2 channel ids of the crop, -1 = none) each pixel sees only its own channel
        B, _, H, W = img.shape
        ds = torch.zeros(B, dtype=torch.long, device=img.device) if ds is None else ds
        w = self.w_rgb[ds].softmax(-1)[:, :, None, None].expand(B, 3, H, W)
        if cfa is not None and bool((cfa >= 0).any()):
            tile = cfa.repeat(1, (H + 1) // 2, (W + 1) // 2)[:, :H, :W]
            w = torch.where((tile >= 0)[:, None], F.one_hot(tile.clamp(min=0), 3).permute(0, 3, 1, 2).to(img.dtype), w)
        return (img * w).sum(1, keepdim=True).clamp(1e-6, 1) ** self.gammas[ds].view(B, 1, 1, 1)

    def sensor(self, ds):
        # per sample: thresholds (C_on, C_off), (B, 2): measured where the dataset has been measured, else the initial values
        c = self.log_c.exp()[ds]
        m, ok = self.c_measured()
        return torch.where(ok[ds, None], m[ds], torch.stack([c, c * self.log_r.exp()[ds]], 1))

    def rate(self, s, slope, dt, nu_scale=1.0, C=None):
        # the events the model expects per unit tau, ON and OFF: (B, 2, T, H*W) from the path's slope dL/dtau (B, T, H*W):
        # (kappa_rise relu(slope) + kappa_fall relu(-slope)) / C_pol + nu_pol dt. v9.3: the only event rule (no crossings,
        # no tube; v9.23's residual events). C: thresholds (B, 2, 1, H*W) (sampler), else the sensor's; nu_scale: background
        # as set in a sensor profile (1 = learned)
        k, nu = s["kappa"].flatten(3), s["nu"].flatten(2) * nu_scale
        C = self.sensor(s["ds"])[:, :, None, None] if C is None else C
        up, down = F.relu(slope)[:, None], F.relu(-slope)[:, None]
        dt = torch.as_tensor(dt, dtype=nu.dtype, device=nu.device).view(-1, 1, 1)
        return (k[:, :, :1] * up + k[:, :, 1:] * down) / C + (nu * dt)[:, :, None]

    @torch.no_grad()
    def measure_thresholds(self, p, b, pix, pol, momentum=0.99, min_px=100):
        # over a gap the events of a pixel add up to its brightness change: E[c_on N_on - c_off N_off | d] = d, d = L1 - L0,
        # whatever the path did in between. The counts are the noisy side, so the fit is counts on
        # change: the equation weighted by the rising part max(d, 0) and by the falling part max(-d, 0) gives two linear
        # equations for (c_on, c_off) per dataset, kept as running sums like BatchNorm statistics
        H, W = p["H"], p["W"]
        L0, L1 = (torch.log(p[k][:, 0, :H, :W] + self.eps).flatten() for k in ("y0", "y1"))
        key, d = b * H * W + pix, L1 - L0
        x = torch.stack([torch.bincount(key[pol > 0], minlength=len(d)), -torch.bincount(key[pol < 0], minlength=len(d))], 1).float()
        m = (d.abs() >= C_RANGE[0]) & (d.abs() <= C_RANGE[1])
        ds, x, d = p["ds"].repeat_interleave(H * W)[m], x[m], d[m]
        z = torch.stack([d.clamp(min=0), (-d).clamp(min=0)], 1)
        n = torch.bincount(ds, minlength=len(self.c_zd)).float()
        zx = torch.zeros_like(self.c_zx).index_add_(0, ds, z[:, :, None] * x[:, None]) / n.clamp(min=1)[:, None, None]
        zd = torch.zeros_like(self.c_zd).index_add_(0, ds, z * d[:, None]) / n.clamp(min=1)[:, None]
        w = torch.where(self.c_zd.abs().sum(1) > 0, 1 - momentum, 1.0) * (n >= min_px)  # first batch of a dataset: as is
        self.c_zx.mul_(1 - w[:, None, None]).add_(w[:, None, None] * zx)
        self.c_zd.mul_(1 - w[:, None]).add_(w[:, None] * zd)

    def c_measured(self):
        # (C_on, C_off) per dataset from the running sums, and which datasets have been measured
        c = torch.linalg.solve(self.c_zx + 1e-6 * torch.eye(2, device=self.c_zx.device), self.c_zd.unsqueeze(-1))[..., 0]
        return c.clamp(0.02, 5.0), (self.c_zd.abs().sum(1) > 0) & (c > 0).all(-1)

    def upgrade(self, sd):
        # v9.23-family checkpoints (v9.3 starts from one): one sensor value -> every dataset; the decoder's gate drops the
        # note's columns (exact for abl-nonote, which fed them zeros); the backbone's LoRA update is merged into its weights
        # (the backbone is fine-tuned whole now); the note writer, guesser, probe head and tube table are not loaded
        own = self.state_dict()
        sd = {k: v.expand_as(own[k]).clone() if k in own and v.dim() == 0 and own[k].dim() == 1 else v for k, v in sd.items()}
        w, n = sd.get("decoder.gate.weight"), own["decoder.gate.weight"].shape[1]
        if w is not None and w.shape[1] > n:
            sd["decoder.gate.weight"] = w[:, :n]
        return merge_lora(sd, own)

    def load_state_dict(self, sd, strict=False):
        return super().load_state_dict(self.upgrade(sd), strict=strict)

    def _ac(self, x):
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp and x.is_cuda)

    def _pad(self, x):
        H, W = x.shape[-2:]
        y = F.pad(x.reshape(-1, *x.shape[-3:]), (0, -W % self.mult, 0, -H % self.mult), mode="replicate")
        return y.view(*x.shape[:-2], *y.shape[-2:])

    def prepare(self, i0, i1, ds=None, cfa=None):
        # frame-only inputs of the decoder, padded to the patch grid; ds: dataset id per sample
        H, W = i0.shape[-2:]
        i0, i1 = self._pad(i0), self._pad(i1)
        ds = torch.zeros(len(i0), dtype=torch.long, device=i0.device) if ds is None else ds
        y0, y1 = self.bright(i0, ds, cfa), self.bright(i1, ds, cfa)
        return dict(x=torch.cat([i0, i1], 1), i0=i0, i1=i1, y0=y0, y1=y1, H=H, W=W, ds=ds, cfa=cfa)

    def predict(self, ctx, ctx_tau, dt):
        # the image side: F on the code grid
        ctx = self._pad(ctx)
        with self._ac(ctx):
            f = self.student(ctx, ctx_tau, dt).float()
        return self.to_z(f)

    def decode(self, p, z):
        # path code -> trajectory state used by render() and the event rate
        with self._ac(z):
            out = self.decoder(p["x"], z)
        H, W, B, K = p["H"], p["W"], z.shape[0], self.K
        a, b, d, kap, nu = out.float()[..., :H, :W].split([2 * K, 2 * K, VIS + 1, 4, 2], 1)
        bound = lambda x, m: m * torch.tanh(x / m)  # flows stay within +-flow_scale px per term, visibility logits within +-6
        crop = lambda t: t[..., :H, :W]
        return dict(y0=crop(p["y0"]), y1=crop(p["y1"]), ds=p["ds"], cfa=p["cfa"],
                    a=bound(a, self.flow_scale).reshape(B, K, 2, H, W), b=bound(b, self.flow_scale).reshape(B, K, 2, H, W),
                    d=bound(d, 6.0),
                    # events per threshold of path change, (B, ON / OFF, rise / fall, H, W): 0.01 at z = 0
                    kappa=KAPPA0 * bound(kap, 8.0).exp().view(B, 2, 2, H, W),
                    # background events per pixel per second, (B, ON / OFF, H, W): model.nu split evenly at z = 0
                    nu=self.nu0 / 2 * bound(nu, 8.0).exp())

    def flows(self, s, tau):
        # backward flows from the pixel at time tau to frame 0 / frame 1:
        # F0 = sum_k a_k tau^(k+1)  (zero at tau = 0),  F1 = sum_k b_k (1 - tau)^(k+1)  (zero at tau = 1)
        k = torch.arange(self.K, device=tau.device, dtype=tau.dtype).view(1, -1, 1, 1, 1)
        return (s["a"] * tau.unsqueeze(1) ** (k + 1)).sum(1), (s["b"] * (1 - tau).unsqueeze(1) ** (k + 1)).sum(1)

    def render(self, s, tau):
        # log intensity L(tau) and linear intensity Y(tau), tau: (B,) or (B,1,H,W)
        # Y = (w0*Y0(p+F0) + w1*Y1(p+F1)) / (w0+w1),  w0=(1-tau)V, w1=tau(1-V),  V = sigmoid(cubic in tau)
        tau = tau.view(-1, 1, 1, 1) if tau.dim() == 1 else tau
        F0, F1 = self.flows(s, tau)
        j = torch.arange(VIS + 1, device=tau.device, dtype=tau.dtype).view(1, -1, 1, 1)
        V = torch.sigmoid((s["d"] * tau ** j).sum(1, keepdim=True))
        w0, w1 = (1 - tau) * V, tau * (1 - V)
        Y = (w0 * warp(s["y0"], F0) + w1 * warp(s["y1"], F1)) / (w0 + w1 + 1e-6)
        return torch.log(Y + self.eps), Y



def build_model(cfg):
    # one gamma per entry of data.sets (position = dataset id; null entries keep the ids of the others)
    g = cfg["model"].get("gamma", 2.2)
    gammas = [(v or {}).get("gamma", g) for v in (cfg["data"].get("sets") or {}).values()] or [g]
    m = EvTween(**cfg["model"], context=cfg["data"]["context"], gammas=gammas)
    # the pixel refractory period per dataset (s), a sensor parameter in training and generation: one value for every
    # dataset or {name: value}; 0 / absent = none
    r = (cfg.get("sensor") or {}).get("refractory_period_s", 0.0) or 0.0
    names = list((cfg["data"].get("sets") or {}).keys()) or [None]
    m.refractory = [float(r.get(k, 0.0) if isinstance(r, dict) else r) for k in names]
    return m
