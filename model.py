import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

# official V-JEPA 2.1 ViT-B checkpoint, distilled from ViT-G (the hub file in facebookresearch/vjepa2 points its downloads
# to localhost). v9.11: ViT-B/16 (87M, 768 channels, 12 blocks) instead of ViT-L/16 (305M, 1024, 24)
VJEPA21_URL = "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt"
LEVJEPA_ID = "galilai-group/LeVJEPA-VideoMix-Large"
NOISE_BINS = 16  # brightness bins of the measured frame noise (tube width)
C_RANGE = (0.5, 2.0)  # |L1 - L0| of the pixels that measure the thresholds: above the frame noise, below the sensor's speed limit
KAPPA0 = 0.01  # residual events per threshold of raw path change at z = 0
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


def _play(L, eps, ts, out):
    # play operator along the times ts: the path stays put until the tube [L - eps, L + eps] pushes it. Free start: the
    # value that stays inside the tube longest, on the side of the first push (inside the tube all the way: the middle).
    # Adds the path to out; returns where it was pushed (side: -1 lower edge, +1 upper edge, 0 not pushed) and the start's
    # sources (start = (L[ka] + sa * eps + L[kb] + sb * eps) / 2)
    lo_max, hi_min = L[:, ts[0]] - eps, L[:, ts[0]] + eps
    ia = torch.full(eps.shape, ts[0], dtype=torch.long, device=L.device)
    ib, ka, start, sd = ia.clone(), ia.clone(), torch.zeros_like(eps), torch.zeros_like(eps)
    done = torch.zeros_like(eps, dtype=torch.bool)
    for t in ts[1:]:
        lo, hi = L[:, t] - eps, L[:, t] + eps
        up, dn = ~done & (lo > hi_min), ~done & (hi < lo_max)
        start = torch.where(up, hi_min, torch.where(dn, lo_max, start))
        ka = torch.where(up, ib, torch.where(dn, ia, ka))
        sd = torch.where(up | dn, up.float() - dn.float(), sd)
        done = done | up | dn
        m = lo > lo_max
        lo_max, ia = torch.where(m, lo, lo_max), torch.where(m, t, ia)
        m = hi < hi_min
        hi_min, ib = torch.where(m, hi, hi_min), torch.where(m, t, ib)
    start = torch.where(done, start, (lo_max + hi_min) / 2)
    kb, ka = torch.where(done, ka, ib), torch.where(done, ka, ia)
    sb, sa = torch.where(done, sd, 1.0), torch.where(done, sd, -1.0)
    g, side = start, torch.zeros(L.shape, dtype=torch.int8, device=L.device)
    for t in ts:
        lo, hi = L[:, t] - eps, L[:, t] + eps
        up, dn = g < lo, g > hi
        g = torch.where(up, lo, torch.where(dn, hi, g))
        side[:, t] = dn.to(torch.int8) - up.to(torch.int8)
        out[:, t] += g
    return side, ka, kb, sa, sb


class Taut(torch.autograd.Function):
    # least-event path in the tube |g - L| <= eps along time (L: (B, T, N), eps: (B, N)): the taut string, taken as the mean
    # of the forward and the backward play-operator paths (free ends). Every value of a play path is one value of L -+ eps
    # (or the mean of two), so backward sends each gradient to that value and only an int8 side per step is kept
    @staticmethod
    def forward(ctx, L, eps):
        T, out, saved = L.shape[1], torch.zeros_like(L), []
        for ts in (range(T), range(T - 1, -1, -1)):
            saved += _play(L, eps, list(ts), out)
        ctx.save_for_backward(*saved)
        return out / 2

    @staticmethod
    def backward(ctx, grad):
        T, grad = grad.shape[1], grad / 2
        gL, geps = torch.zeros_like(grad), torch.zeros_like(grad[:, 0])
        for n, ts in enumerate((range(T), range(T - 1, -1, -1))):
            side, ka, kb, sa, sb = ctx.saved_tensors[5 * n:5 * n + 5]
            r = torch.zeros_like(geps)  # gradient of the steps since the last push, walking back
            for t in reversed(list(ts)):
                r = r + grad[:, t]
                s = side[:, t].to(grad.dtype)
                gL[:, t] += torch.where(s != 0, r, 0)
                geps += s * r
                r = torch.where(s != 0, 0, r)
            for k, sk in ((ka, sa), (kb, sb)):  # steps before the first push hold the start value
                gL.scatter_add_(1, k[:, None], r[:, None] / 2)
                geps += sk * r / 2
        return gL, geps


def taut(L, eps):
    return Taut.apply(L, eps)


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


def vit_blocks(net):
    # the transformer blocks of the backbone (V-JEPA 2.1: net.blocks; LeVJEPA's Hugging Face model: net.encoder.blocks)
    found = [m for n, m in net.named_modules() if n.split(".")[-1] == "blocks" and isinstance(m, nn.ModuleList)]
    assert len(found) == 1 and all(isinstance(getattr(getattr(b, "attn", None), k, None), nn.Linear)
                                   for b in found[0] for k in ("qkv", "proj")), "LoRA: no ViT blocks with attn.qkv / attn.proj found"
    return found[0]


def add_lora(lin, r):
    # low-rank update on a frozen nn.Linear: y = W x + b + B (A x); B starts at 0, so the layer starts unchanged
    lin.lora_A = nn.Parameter(torch.empty(r, lin.in_features))
    lin.lora_B = nn.Parameter(torch.zeros(lin.out_features, r))
    nn.init.kaiming_uniform_(lin.lora_A, a=math.sqrt(5))
    lin.register_forward_hook(lambda m, inp, out: out + F.linear(F.linear(inp[0], m.lora_A), m.lora_B))


class Backbone(nn.Module):
    # frozen pretrained video encoder, built and loaded with the authors' own code;
    # "none" is a trainable per-frame patch embedding (baseline without world knowledge).
    # lora_rank > 0: LoRA on the attention (qkv, proj) of the last lora_blocks blocks (V-JEPA 2.1 or LeVJEPA); the rest stays
    # frozen
    def __init__(self, kind, dim, lora_rank=0, lora_blocks=8):
        super().__init__()
        self.kind = kind
        if kind == "vjepa2_1":
            self.net, _ = torch.hub.load("facebookresearch/vjepa2", "vjepa2_1_vit_base_384", pretrained=False)
            sd = torch.hub.load_state_dict_from_url(VJEPA21_URL, map_location="cpu")["ema_encoder"]
            self.net.load_state_dict({k.replace("module.", "").replace("backbone.", ""): v for k, v in sd.items()})
            self.tubelet, self.dim = 2, self.net.embed_dim
        elif kind == "levjepa":
            from transformers import AutoModel
            self.net = AutoModel.from_pretrained(LEVJEPA_ID, trust_remote_code=True)
            self.tubelet, self.dim = self.net.config.tubelet_size, self.net.config.embed_dim
        else:
            self.net, self.tubelet, self.dim = nn.Conv2d(3, dim, 16, stride=16), 1, dim
        if kind != "none":
            self.net.eval().requires_grad_(False)
        self.lora = bool(lora_rank) and kind != "none"  # "none" is trained whole anyway
        if self.lora:
            blocks = vit_blocks(self.net)
            assert 0 < lora_blocks <= len(blocks), f"model.lora_blocks: 1 to {len(blocks)}"
            for blk in blocks[-lora_blocks:]:
                add_lora(blk.attn.qkv, lora_rank)
                add_lora(blk.attn.proj, lora_rank)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1), persistent=False)

    def train(self, mode=True):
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
        # with LoRA, gradients reach only its blocks: no frozen weight needs them, so nothing is stored for the blocks before
        with torch.set_grad_enabled(self.lora and torch.is_grad_enabled()):
            tok = self.net(x) if self.kind == "vjepa2_1" else self.net(pixel_values=x).last_hidden_state[:, 1:]
        return tok.reshape(B, T // self.tubelet, H // 16, W // 16, self.dim)


class Student(nn.Module):
    # the image side: frozen video backbone (or LoRA-tuned) on the context frames + conv head: the time slots stacked on
    # channels, ConvNeXt blocks on the token grid, then 16 / patch cells per token side. No position code and no attention:
    # any image size. I0, I1 at full resolution through a conv encoder join on the code grid, then 2 more blocks there:
    # the pixel detail the 16 px tokens lack. Its last layer starts at 0 (the branch starts as no change)
    def __init__(self, backbone, dim, depth, patch=16, lora_rank=0, lora_blocks=8, context=4, width=64):
        super().__init__()
        self.up = 16 // patch  # path-code cells per backbone token side (patch 8: 2 x 2 per 16 x 16 token)
        self.backbone = Backbone(backbone, dim, lora_rank, lora_blocks)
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
        # ctx: frames up to I0 then from I1 on (gap frames never included); ctx_tau: their times in gap units
        B, T = ctx.shape[:2]
        tok, tt = [], []
        for side in (slice(0, T // 2), slice(T // 2, T)):  # encode each side alone so the backbone never sees a fake jump
            tok.append(self.backbone(ctx[:, side]))
            tt.append(ctx_tau[:, side].reshape(B, -1, self.backbone.tubelet).mean(-1))
        tok, tt = torch.cat(tok, 1), torch.cat(tt, 1)  # (B, slots, h, w, D) in time order, (B, slots)
        x = self.inp(tok.permute(0, 1, 4, 2, 3).flatten(1, 2))
        x = x + self.time(torch.cat([fourier(tt).flatten(1), fourier(dt.reshape(B).log())], -1))[..., None, None]
        return self.fine(self.out(self.blocks(x)) + self.pix(ctx[:, T // 2 - 1:T // 2 + 1].flatten(1, 2)))


class EventEncoder(nn.Module):
    # conv encoder to the code grid (patch = 2 ** levels px): the note writer's on the gap's real events (time-binned), the
    # student's pixel branch on I0, I1; depth blocks per level, max(2, depth) at the end (levels 4, depth 1: the v5 encoder)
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


def note_head(cin, dim, n):
    # code grid -> the note's grid (two 2 x 2 steps: 4 x 4 code cells, 32 px at patch 8; a block on each grid) -> mean and
    # log spread of n numbers. Last layer: weights 0, log spread -2: the note starts as N(0, 0.14^2) on both sides (no KL,
    # little noise into the decoder, so the noise it does make pushes the writer to make the note informative)
    head = nn.Sequential(nn.Conv2d(cin, dim, 1), Block(dim), LayerNorm2d(dim), nn.Conv2d(dim, dim, 2, stride=2), Block(dim),
                         LayerNorm2d(dim), nn.Conv2d(dim, dim, 2, stride=2), Block(dim), LayerNorm2d(dim),
                         nn.Conv2d(dim, 2 * n, 1))
    nn.init.zeros_(head[-1].weight)
    nn.init.constant_(head[-1].bias, -2.0)
    nn.init.zeros_(head[-1].bias[:n])
    return head


class Decoder(nn.Module):
    # frames + code z (the image side's F and the note) -> per-pixel path coefficients; every coefficient is gated by z, so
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
    def __init__(self, width=64, depth=(4, 4, 12, 8), K=2, z_dim=64, flow_scale=64.0, gamma=2.2,
                 eps=0.01, c_init=0.25, r_init=1.0, backbone="vjepa2_1", pred_dim=512, pred_depth=8, bins=32, amp=True,
                 gammas=None, sigma_event=0.2, nu=0.1, tube="measured", measure_c=True, patch=8, enc_depth=6, lora_rank=0,
                 lora_blocks=8, context=4, note_dim=16):
        super().__init__()
        self.K, self.flow_scale, self.gamma, self.eps, self.amp = K, flow_scale, gamma, eps, amp
        self.mult = max(16, 4 * patch, 2 ** (len(depth) - 1))  # frames padded so the note's grid (4 code cells) fits
        assert patch in (4, 8, 16), "model.patch: 4, 8 or 16 px"
        self.patch = patch  # path code cell size (px): one z per patch x patch pixels
        # v9: the image side (student) gives F on the code grid; the note writer (event encoder + post, training only) and
        # the guesser (prior, on F) give the note: note_dim numbers per 4 x 4 code cells, a KL apart. The decoder gets F
        # and one draw of the note (the writer's in training, the guesser's at test)
        self.teacher = EventEncoder(2 * bins, z_dim, width, int(math.log2(patch)), enc_depth)
        self.post = note_head(2 * z_dim, z_dim, note_dim)  # events + F (no gradient into F)
        self.prior = note_head(z_dim, z_dim, note_dim)
        # crossings come from the least-event path in the frame-noise tube; its width is measured (no learned map).
        # "scalar": times one learned factor per dataset; false: no tube
        self.tube = {True: "measured", None: False}.get(tube, tube)
        assert self.tube in (False, "measured", "scalar"), "model.tube: measured | scalar | false"
        self.measure_c = measure_c  # thresholds measured from frames + event counts instead of learned
        # outputs: flows a, b (2K each), visibility (VIS + 1), residual rate kappa (ON / OFF x rise / fall), nu (ON / OFF)
        self.decoder = Decoder(6, z_dim + note_dim, 4 * K + VIS + 1 + 6, width, depth)
        self.student = Student(backbone, pred_dim, pred_depth, patch, lora_rank, lora_blocks, context, width)
        self.to_z = nn.Conv2d(pred_dim, z_dim, 1)
        self.to_counts = nn.Conv2d(pred_dim, 2 * bins, 1)
        # one sensor and one brightness mapping per dataset (cameras differ), picked by the dataset id of each sample
        n = len(gammas or [gamma])
        full = lambda v: nn.Parameter(torch.full((n,), math.log(v)))
        self.log_c, self.log_r = full(c_init), full(r_init)          # ON threshold, C_off / C_on
        self.log_k = full(4.0)                                        # inverse-Gaussian shape (timing regularity)
        if self.tube == "scalar":
            self.log_tube = nn.Parameter(torch.zeros(n))              # log factor on the measured tube width
        # sigma_event: threshold spread per event (fraction of c), fixed in the config (None = learned: it then soaks up the
        # path's errors). nu: background events per pixel per second at z = 0 (the decoder scales it per pixel and polarity)
        assert nu > 0, "model.nu: background rate at z = 0, > 0"
        self.k_fixed, self.nu0 = None if sigma_event is None else sigma_event ** -2, nu
        self.w_rgb = nn.Parameter(torch.tensor([[0.299, 0.587, 0.114]]).log().repeat(n, 1))  # RGB weights (softmax), learned
        self.register_buffer("gammas", torch.tensor(gammas or [gamma], dtype=torch.float32), persistent=False)  # from config
        if self.tube:  # frame noise sigma_L per dataset and brightness bin, measured during training (0 = not measured yet)
            self.register_buffer("noise", torch.zeros(n, NOISE_BINS))
        if measure_c:  # running moment equations of the threshold fit per dataset (0 = not measured yet)
            self.register_buffer("c_zx", torch.zeros(n, 2, 2))
            self.register_buffer("c_zd", torch.zeros(n, 2))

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
        # per sample: thresholds (C_on, C_off), IG shape k
        c = self.log_c.exp()[ds]
        k = self.log_k.exp()[ds] if self.k_fixed is None else torch.full_like(c, self.k_fixed)
        C = torch.stack([c, c * self.log_r.exp()[ds]], 1)
        if self.measure_c:  # measured thresholds where the dataset has been measured, else the initial value
            m, ok = self.c_measured()
            C = torch.where(ok[ds, None], m[ds], C)
        return C, k

    def residual_rate(self, s, slope, dt, nu_scale=1.0, C=None):
        # residual events per unit tau (they don't reset the pixel), ON and OFF: (B, 2, T, H*W) from the raw path's slope
        # dL/dtau (B, T, H*W), not the taut path's, so change the tube flattens can still make events where z says so:
        # (kappa_rise relu(slope) + kappa_fall relu(-slope)) / C_pol + nu_pol dt. C: thresholds (B, 2, 1, H*W) (sampler),
        # else the sensor's; nu_scale: background as set in a sensor profile (1 = learned)
        k, nu = s["kappa"].flatten(3), s["nu"].flatten(2) * nu_scale
        C = self.sensor(s["ds"])[0][:, :, None, None] if C is None else C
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

    def noise_bin(self, L):
        # brightness bin of L = log(Y + eps): NOISE_BINS equal steps from log(eps) (black) to 0 (white)
        lo = math.log(self.eps)
        return ((L - lo) / -lo * NOISE_BINS).long().clamp(0, NOISE_BINS - 1)

    @torch.no_grad()
    def measure_noise(self, p, b, pix, momentum=0.99, min_px=100):
        # running frame-noise table, like BatchNorm statistics: a pixel without events in the gap saw no change, so its
        # L1 - L0 is the noise of two frames: sigma_L = median |L1 - L0| / 0.6745 / sqrt(2), per dataset and brightness bin
        H, W = p["H"], p["W"]
        L0, L1 = (torch.log(p[k][:, 0, :H, :W] + self.eps).flatten() for k in ("y0", "y1"))
        quiet = torch.ones_like(L0, dtype=torch.bool)
        quiet[b * H * W + pix] = False
        if not quiet.any():
            return
        key = (p["ds"].repeat_interleave(H * W) * NOISE_BINS + self.noise_bin((L0 + L1) / 2))[quiet]
        d, o = (L1 - L0)[quiet].abs().sort()
        key, o = key[o].sort(stable=True)  # grouped by key, sorted by |L1 - L0| inside each group
        n = torch.bincount(key, minlength=self.noise.numel())
        mid = d[o][(n.cumsum(0) - n + n // 2).clamp(max=len(d) - 1)] / 0.6745 / math.sqrt(2)
        old = self.noise.view(-1)
        old.copy_(torch.where(n >= min_px, torch.where(old > 0, momentum * old + (1 - momentum) * mid, mid), old))

    def noise_table(self):
        # bins without a measurement take the nearest measured bin of their dataset (none measured: 0, no tube)
        j = torch.arange(NOISE_BINS, device=self.noise.device)
        dist = torch.where(self.noise[:, None] > 0, (j[:, None] - j[None]).abs().float(), math.inf)
        return self.noise.gather(1, dist.argmin(-1))

    def tube_eps(self, s):
        # tube half-width per pixel (B, H*W): 1.96 / sqrt(2) x the frame noise at its brightness, so 95% of pixels that only
        # see noise (L1 - L0 ~ N(0, 2 sigma^2)) fit a flat path ("scalar": times one learned factor per dataset)
        L0, L1 = (torch.log(s[k][:, 0] + self.eps).flatten(1) for k in ("y0", "y1"))
        eps = 1.96 / math.sqrt(2) * self.noise_table()[s["ds"][:, None], self.noise_bin((L0 + L1) / 2)]
        return eps * self.log_tube.exp()[s["ds"], None] if self.tube == "scalar" else eps

    def paths(self, L, s):
        # what the pixels see, from the raw path L (B, T, H*W): the taut path in the tube (crossings), or L without a tube
        return taut(L, self.tube_eps(s)) if self.tube else L

    def upgrade(self, sd):
        # older checkpoints: one sensor value -> every dataset. v8.3 -> v9: the event encoder drops its frame inputs (the
        # last 6 channels) and the gate's weights for the note start as a fresh layer's (PyTorch's default bound). Tiny
        # ones leave the note unused: the decoder then neither gains from it nor suffers its noise, so nothing pushes it
        own = self.state_dict()
        sd = {k: v.expand_as(own[k]).clone() if k in own and v.dim() == 0 and own[k].dim() == 1 else v for k, v in sd.items()}
        w, o = sd.get("teacher.net.0.weight"), own["teacher.net.0.weight"]
        if w is not None and w.shape[1] == o.shape[1] + 6:
            sd["teacher.net.0.weight"] = w[:, :o.shape[1]]
        w, o = sd.get("decoder.gate.weight"), own["decoder.gate.weight"]
        if w is not None and w.shape[0] == o.shape[0] and w.shape[1] < o.shape[1]:
            new = torch.empty(w.shape[0], o.shape[1] - w.shape[1], 1, 1).uniform_(-1, 1) / math.sqrt(o.shape[1])
            sd["decoder.gate.weight"] = torch.cat([w, new.to(w)], 1)
        return sd

    def load_state_dict(self, sd, strict=False):
        return super().load_state_dict(self.upgrade(sd), strict=strict)

    def frozen(self, name):
        # pretrained video backbone weights; its LoRA weights are trained and saved
        return name.startswith("student.backbone.net.") and self.student.backbone.kind != "none" and ".lora_" not in name

    def fixed(self, name):
        return (name == "log_k" and self.k_fixed is not None) or (name in ("log_c", "log_r") and self.measure_c)

    def state(self):
        # checkpoint without the frozen pretrained networks (reloaded from their official sources)
        return {k: v for k, v in self.state_dict().items() if not self.frozen(k)}

    def _ac(self, x):
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp and x.is_cuda)

    def _pad(self, x):
        H, W = x.shape[-2:]
        y = F.pad(x.reshape(-1, *x.shape[-3:]), (0, -W % self.mult, 0, -H % self.mult), mode="replicate")
        return y.view(*x.shape[:-2], *y.shape[-2:])

    def prepare(self, i0, i1, ds=None, cfa=None):
        # frame-only inputs shared by teacher and decoder, padded to the patch grid; ds: dataset id per sample
        H, W = i0.shape[-2:]
        i0, i1 = self._pad(i0), self._pad(i1)
        ds = torch.zeros(len(i0), dtype=torch.long, device=i0.device) if ds is None else ds
        y0, y1 = self.bright(i0, ds, cfa), self.bright(i1, ds, cfa)
        return dict(x=torch.cat([i0, i1], 1), i0=i0, i1=i1, y0=y0, y1=y1, H=H, W=W, ds=ds, cfa=cfa)

    def predict(self, ctx, ctx_tau, dt, head="z"):
        # the image side: F on the code grid (head "counts": the probe's event counts)
        ctx = self._pad(ctx)
        with self._ac(ctx):
            f = self.student(ctx, ctx_tau, dt).float()
        return (self.to_z if head == "z" else self.to_counts)(f)

    def _note(self, x):
        mu, ls = x.float().chunk(2, 1)
        return torch.cat([mu, 5 * torch.tanh(ls / 5)], 1)  # log spread within +-5

    def encode(self, p, voxel, f):
        # the note writer (training only): the gap's real events + what the image side already knows (F, no gradient into
        # it) -> mean and log spread of the note
        v = torch.log1p(self._pad(voxel))
        with self._ac(v):
            return self._note(self.post(torch.cat([self.teacher(v).float(), f.detach()], 1)))

    def guess(self, f):
        # the guesser: what the note may say, from the image side alone -> mean and log spread of the note
        with self._ac(f):
            return self._note(self.prior(f))

    def code(self, f, m, gen=None):
        # the decoder's input: F and one draw of the note (m: mean and log spread), brought to the code grid
        mu, ls = m.chunk(2, 1)
        r = mu + ls.exp() * torch.randn(mu.shape, device=mu.device, dtype=mu.dtype, generator=gen)
        return torch.cat([f, F.interpolate(r, size=f.shape[-2:], mode="bilinear", align_corners=False)], 1)

    def decode(self, p, z):
        # path code -> trajectory state used by render() and the residual event rate
        with self._ac(z):
            out = self.decoder(p["x"], z)
        H, W, B, K = p["H"], p["W"], z.shape[0], self.K
        a, b, d, kap, nu = out.float()[..., :H, :W].split([2 * K, 2 * K, VIS + 1, 4, 2], 1)
        bound = lambda x, m: m * torch.tanh(x / m)  # flows stay within +-flow_scale px per term, visibility logits within +-6
        crop = lambda t: t[..., :H, :W]
        return dict(y0=crop(p["y0"]), y1=crop(p["y1"]), ds=p["ds"], cfa=p["cfa"],
                    a=bound(a, self.flow_scale).reshape(B, K, 2, H, W), b=bound(b, self.flow_scale).reshape(B, K, 2, H, W),
                    d=bound(d, 6.0),
                    # residual events per threshold of raw path change, (B, ON / OFF, rise / fall, H, W): 0.01 at z = 0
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
    # one gamma per entry of data.sets (position = dataset id); older configs: one dataset
    g = cfg["model"].get("gamma", 2.2)
    gammas = [(v or {}).get("gamma", g) for v in (cfg["data"].get("sets") or {}).values()] or [g]
    m = EvTween(**cfg["model"], bins=cfg["data"]["bins"], context=cfg["data"]["context"], gammas=gammas)
    # v9.2: the pixel refractory period per dataset (s), a sensor parameter for generation (physics.profile): one value for
    # every dataset or {name: value}; 0 / absent = none (v9.11 and older)
    r = (cfg.get("sensor") or {}).get("refractory_period_s", 0.0) or 0.0
    names = list((cfg["data"].get("sets") or {}).keys()) or [None]
    m.refractory = [float(r.get(k, 0.0) if isinstance(r, dict) else r) for k in names]
    return m


# ---------------------------------------------------------------------------------------------------------------------
# v10: continuous passage decoder on the frozen v9.23 stack (README, v10)

EPS_T = 1e-6  # shortest passage segment (gap units); shorter ones are coincident knots (logged)
ANCHORS = (0.125, 0.375, 0.625, 0.875)  # time anchors of the motion-guided samples


def passages(raw):
    # raw (..., 2, 4) -> per passage the signed peak A (log units) and arrival a, peak m, departure b in (0, 1), the cumulative
    # shares of softmax(z1, z2, z3, 0) in FP32: a > 0 and b < 1, so r = 0 at both frames
    raw = raw.float()
    c = torch.softmax(torch.cat([raw[..., 1:], torch.zeros_like(raw[..., :1])], -1), -1).cumsum(-1)
    return raw[..., 0], c[..., 0], c[..., 1], c[..., 2]


def passage_r(u, A, a, m, b):
    # r(u) = sum_k A_k phi(u; a_k, m_k, b_k), phi the asymmetric triangle (0 outside (a, b), 1 at m); u (..., K), passages
    # (..., 2) -> (..., K)
    u = u[..., None]
    A, a, m, b = (q[..., None, :] for q in (A, a, m, b))
    up = ((u - a) / (m - a).clamp(min=EPS_T)).clamp(0, 1)
    down = ((b - u) / (b - m).clamp(min=EPS_T)).clamp(0, 1)
    return (A * torch.minimum(up, down)).sum(-1)


@torch.no_grad()
def frozen_gap(model, i0, i1, ctx, ctx_tau, dt, ds, cfa, gen):
    # the frozen v9.23 stack on a batch of gaps: renderer state s, code z (F and one draw of the prior note) and the backward
    # flows to frame 0 / 1 at the anchors, (B, 4, 2, 2, H, W) in px (x, y)
    p = model.prepare(i0, i1, ds, cfa)
    f = model.predict(ctx, ctx_tau, dt)
    z = model.code(f, model.guess(f), gen)
    s = model.decode(p, z)
    tau = lambda u: torch.full((i0.shape[0], 1, 1, 1), u, device=i0.device)
    return s, z, torch.stack([torch.stack(model.flows(s, tau(u)), 1) for u in ANCHORS], 1)


@torch.no_grad()
def frozen_clips(model, batch, context, S, gen):
    # every gap of a batch of clips (data.ClipDataset) through the frozen stack, B * G at once: the raw path on a uniform
    # grid of S steps, (B, G, S + 1, H*W), and the decoder's inputs
    fr, ts, ta = batch["frames"], batch["ts"], batch["ta"]
    B, c, G = fr.shape[0], context, ta.shape[1] - 1
    H, W = fr.shape[-2:]
    dt = ta[:, 1:] - ta[:, :-1]
    i0, i1 = fr[:, c - 1:c - 1 + G].flatten(0, 1), fr[:, c:c + G].flatten(0, 1)
    ctx = torch.stack([fr[:, n:n + 2 * c] for n in range(G)], 1).flatten(0, 1)
    tau = ((torch.stack([ts[:, n:n + 2 * c] for n in range(G)], 1) - ta[:, :-1, None]) / dt[..., None]).float().flatten(0, 1)
    s, z, fl = frozen_gap(model, i0, i1, ctx, tau, dt.flatten().float(), batch["ds"].repeat_interleave(G),
                          batch["cfa"].repeat_interleave(G, 0), gen)
    L = base_path(model, s, torch.linspace(0, 1, S + 1).tolist())
    return dict(L=L.view(B, G, S + 1, H * W), L5=L[:, ::S // 4], i0=i0, i1=i1, z=z, dt=dt.flatten().float(), fl=fl, s=s)


@torch.no_grad()
def base_path(model, s, us):
    # the frozen renderer's raw log-brightness path at the gap times us: (B, len(us), H, W)
    B = s["y0"].shape[0]
    return torch.stack([model.render(s, torch.full((B,), float(u), device=s["y0"].device))[0][:, 0] for u in us], 1)


class MotionCross(nn.Module):
    # deformable cross-attention to the two endpoint images: per head one sample in each image at each anchor, centred where
    # v9.23's backward flow at the token centre points, plus a learned offset (token units); weights from the query,
    # normalized over the 2 x 4 samples of a head. Offsets and weights start at 0 (flow centres, equal weights)
    def __init__(self, dim, heads):
        super().__init__()
        self.heads, self.n = heads, 2 * len(ANCHORS)
        self.norm, self.v, self.proj = nn.LayerNorm(dim), nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.off, self.w = nn.Linear(dim, heads * self.n * 2), nn.Linear(dim, heads * self.n)
        for lin in (self.off, self.w):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def forward(self, x, ctx):
        # ctx["feat"] (B, 2, h, w, D): endpoint features; ctx["centers"] (B, h, w, 8, 2): flow centres (x, y), token units,
        # frame 0's anchors first
        B, h, w, D = x.shape
        Hh, n, d = self.heads, self.n, D // self.heads
        q = self.norm(x)
        loc = ctx["centers"][:, :, :, None] + self.off(q).view(B, h, w, Hh, n, 2)
        wt = self.w(q).view(B, h, w, Hh, n).softmax(-1)
        v = self.v(ctx["feat"]).view(B, 2, h, w, Hh, d).permute(0, 1, 4, 5, 2, 3).reshape(B * 2 * Hh, d, h, w)
        g = loc.view(B, h, w, Hh, 2, n // 2, 2).permute(0, 4, 3, 1, 2, 5, 6)
        g = torch.stack([2 * g[..., 0] / max(w - 1, 1) - 1, 2 * g[..., 1] / max(h - 1, 1) - 1], -1)
        smp = F.grid_sample(v, g.reshape(B * 2 * Hh, h, w * n // 2, 2).to(v.dtype), align_corners=True, padding_mode="border")
        smp = smp.view(B, 2, Hh, d, h, w, n // 2).permute(0, 4, 5, 2, 1, 6, 3).reshape(B, h, w, Hh, n, d)
        return self.proj((wt[..., None].to(smp.dtype) * smp).sum(-2).reshape(B, h, w, D))


class WindowBlock(nn.Module):
    # pre-norm block on the token grid: self-attention in window x window token windows (shifted by half a window when
    # shift; padding is masked as keys), optional motion-guided cross-attention, MLP x4
    def __init__(self, dim, heads, window, shift, cross):
        super().__init__()
        self.heads, self.win, self.shift = heads, window, window // 2 if shift else 0
        self.n1, self.qkv, self.proj = nn.LayerNorm(dim), nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.cross = MotionCross(dim, heads) if cross else None
        self.n2, self.mlp = nn.LayerNorm(dim), nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def attend(self, x):
        B, h, w, D = x.shape
        k, s = self.win, self.shift
        pb, pr = -(h + s) % k, -(w + s) % k
        x = F.pad(x, (0, 0, s, pr, s, pb))
        keep = F.pad(x.new_ones(1, h, w), (s, pr, s, pb)) > 0
        H2, W2 = x.shape[1:3]
        part = lambda t, c: t.reshape(t.shape[0], H2 // k, k, W2 // k, k, c).transpose(2, 3).reshape(-1, k * k, c)
        xw, mw = part(x, D), part(keep[..., None].expand(B, -1, -1, 1), 1)[..., 0]
        q, kk, v = self.qkv(xw).view(xw.shape[0], k * k, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, kk, v, attn_mask=mw[:, None, None])
        o = self.proj(o.transpose(1, 2).reshape(-1, k * k, D))
        return o.view(B, H2 // k, W2 // k, k, k, D).transpose(2, 3).reshape(B, H2, W2, D)[:, s:s + h, s:s + w]

    def forward(self, x, ctx):
        x = x + self.attend(self.n1(x))
        if self.cross is not None:
            x = x + self.cross(x, ctx)
        return x + self.mlp(self.n2(x))


class PassageDecoder(nn.Module):
    # two signed passages per sensor pixel and gap from the frozen path, the endpoint frames, the code and the flows: one
    # spatial Transformer pass on 8 x 8 px tokens; each token gives its 64 pixels 2 x 4 values (A, z1, z2, z3). Amplitudes
    # start near 0; the time logits start with broad supports peaking near 1/3 (passage 0) and 2/3 (passage 1)
    def __init__(self, z_dim, width=256, heads=8, depth=4, cross=(1, 3), window=8):
        super().__init__()
        self.sig, self.code, self.dt = nn.Linear(256, width), nn.Linear(z_dim, width), nn.Linear(16, width)
        self.img = nn.Conv2d(3, width, 8, stride=8)
        self.blocks = nn.ModuleList([WindowBlock(width, heads, window, i % 2 == 1, i in cross) for i in range(depth)])
        self.norm, self.head = nn.LayerNorm(width), nn.Linear(width, 512)
        with torch.no_grad():
            self.head.weight.normal_(0, 1e-3)
            self.head.weight.view(2, 4, 64, width)[:, 1:].normal_(0, 1e-2)
            bias = self.head.bias.view(2, 4, 64)
            bias.zero_()
            for k, peak in enumerate((1 / 3, 2 / 3)):  # shares 0.05 | peak - 0.05 | 0.95 - peak | 0.05
                bias[k, 2], bias[k, 3] = math.log((peak - 0.05) / 0.05), math.log((0.95 - peak) / 0.05)

    def forward(self, L5, i0, i1, z, dt, flows):
        # L5 (B, 5, H, W): base path at u = 0, 1/4, 1/2, 3/4, 1; i0, i1 (B, 3, H, W); z (B, z_dim, >= H/8, >= W/8); dt (B,) s;
        # flows (B, 4, 2, 2, H, W) -> raw (B, H, W, 2, 4)
        B, _, H, W = L5.shape
        h, w = -(-H // 8), -(-W // 8)
        pad = lambda t: F.pad(t.flatten(0, -4), (0, 8 * w - W, 0, 8 * h - H), mode="replicate").view(*t.shape[:-2], 8 * h, 8 * w)
        fl = F.avg_pool2d(pad(flows).flatten(0, 2), 8).view(B, 4, 2, 2, h, w)
        gy, gx = torch.meshgrid(torch.arange(h, device=L5.device), torch.arange(w, device=L5.device), indexing="ij")
        cen = torch.stack([gx + fl[:, :, :, 0] / 8, gy + fl[:, :, :, 1] / 8], -1).permute(0, 3, 4, 2, 1, 5).reshape(B, h, w, 8, 2)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=L5.is_cuda):
            x = (self.sig(F.pixel_unshuffle(pad(L5[:, 1:] - L5[:, :-1]), 8).permute(0, 2, 3, 1))
                 + self.code(z[:, :, :h, :w].permute(0, 2, 3, 1)) + self.dt(fourier(dt.float().log()))[:, None, None])
            ctx = dict(feat=torch.stack([self.img(pad(i)) for i in (i0, i1)], 1).permute(0, 1, 3, 4, 2), centers=cen)
            for blk in self.blocks:
                x = checkpoint(blk, x, ctx, use_reentrant=False) if torch.is_grad_enabled() else blk(x, ctx)
            out = self.head(self.norm(x)).float()
        out = F.pixel_shuffle(out.permute(0, 3, 1, 2), 8)[:, :, :H, :W]
        return out.permute(0, 2, 3, 1).reshape(B, H, W, 2, 4)
