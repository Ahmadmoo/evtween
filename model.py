import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from camera import K

VJEPA = "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt"  # V-JEPA 2.1 ViT-B: encoder and predictor
P, KT = 8, 4  # a token is 8 x 8 px; a curve token holds 4 of the K values


def fourier(v, n=32):
    f = torch.exp(torch.linspace(0, math.log(100), n // 2, device=v.device))
    a = v.float()[..., None] * f
    return torch.cat([a.sin(), a.cos()], -1)


def grid(h, w, t, dev):
    # positions (3, len(t) h w) of a token grid at the times t: time, row, column; rows and columns in V-JEPA's 16 px units
    t, y, x = torch.meshgrid(torch.as_tensor(t, dtype=torch.float32, device=dev), torch.arange(h, device=dev) * P / 16,
                             torch.arange(w, device=dev) * P / 16, indexing="ij")
    return torch.stack([t.flatten(), y.flatten(), x.flatten()])


def rope(x, pos):
    # V-JEPA's rotary position code on q or k (B, heads, N, D) for the positions pos (N,)
    D = x.shape[-1]
    f = pos[:, None] / 10000 ** (torch.arange(D // 2, device=x.device) / (D / 2))
    s, c = f.sin().repeat_interleave(2, -1).to(x.dtype), f.cos().repeat_interleave(2, -1).to(x.dtype)
    return x * c + torch.stack((-x[..., 1::2], x[..., ::2]), -1).flatten(-2) * s


class Block(nn.Module):
    # V-JEPA 2.1 transformer block (same parameter names), 3D RoPE from explicit token positions
    def __init__(self, dim, heads=12):
        super().__init__()
        self.heads, self.r = heads, 2 * (dim // heads // 3 // 2)
        self.norm1, self.norm2 = nn.LayerNorm(dim, eps=1e-6), nn.LayerNorm(dim, eps=1e-6)
        self.attn = nn.ModuleDict(dict(qkv=nn.Linear(dim, 3 * dim), proj=nn.Linear(dim, dim)))
        self.mlp = nn.ModuleDict(dict(fc1=nn.Linear(dim, 4 * dim), fc2=nn.Linear(4 * dim, dim)))

    def forward(self, x, pos):
        B, N, _ = x.shape
        q, k, v = self.attn.qkv(self.norm1(x)).view(B, N, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        r = self.r
        rot = lambda a: torch.cat([rope(a[..., i * r:(i + 1) * r], pos[i]) for i in range(3)] + [a[..., 3 * r:]], -1)
        x = x + self.attn.proj(F.scaled_dot_product_attention(rot(q), rot(k), v).transpose(1, 2).reshape(B, N, -1))
        return x + self.mlp.fc2(F.gelu(self.mlp.fc1(self.norm2(x))))


class Encoder(nn.Module):
    # V-JEPA 2.1 ViT-B on three slots in one pass: 3 frames before I0 | I0, I1 | 3 frames after I1
    def __init__(self, dim=768, depth=12):
        super().__init__()
        self.gap = nn.Conv3d(3, dim, (2, P, P), (2, P, P))  # V-JEPA's tokenizer (its 16 px kernel summed to 8 px)
        self.ctx = nn.Conv3d(3, dim, (3, P, P), (3, P, P))  # new, shared by both context slots
        self.mod = nn.Parameter(torch.zeros(1, 1, dim))
        self.blocks = nn.ModuleList(Block(dim) for _ in range(depth))
        self.norm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, x, pos):
        # x (B, 3, 8, H, W) -> tokens (B, 3 h w, dim)
        x = torch.cat([m(x[:, :, s]).flatten(2) for m, s in ((self.ctx, slice(0, 3)), (self.gap, slice(3, 5)), (self.ctx, slice(5, 8)))], 2)
        x = x.transpose(1, 2) + self.mod
        for b in self.blocks:
            x = b(x, pos)
        return self.norm(x)


class Head(nn.Module):
    # V-JEPA's predictor as the flow-matching denoiser: the noisy curve tokens stand where its mask tokens stood
    def __init__(self, enc=768, dim=384, depth=12):
        super().__init__()
        self.embed = nn.Linear(enc, dim)
        self.mod = nn.Parameter(torch.zeros(1, 1, dim))
        self.blocks = nn.ModuleList(Block(dim) for _ in range(depth))
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.inp, self.out = nn.Linear(KT * P * P, dim), nn.Linear(dim, KT * P * P)  # new
        self.time = nn.Parameter(torch.zeros(K // KT, 1, dim))
        self.cond = nn.Sequential(nn.Linear(64, dim), nn.SiLU(), nn.Linear(dim, dim))
        nn.init.zeros_(self.out.weight)  # starts at the straight line
        nn.init.zeros_(self.out.bias)

    def forward(self, tok, x, s, dt, pos):
        # tok: encoder tokens; x (B, K, H, W): noisy curve; s (B,): flow step; dt (B,): gap length (s) -> the clean curve
        B, _, H, W = x.shape
        h, w = H // P, W // P
        c = x.reshape(B, K // KT, KT, h, P, w, P).permute(0, 1, 3, 5, 2, 4, 6).reshape(B, K // KT, h * w, -1)
        c = self.inp(c) + self.time + self.cond(torch.cat([fourier(s), fourier(dt.log())], -1).to(c.dtype))[:, None, None]
        y = torch.cat([self.embed(tok), c.flatten(1, 2)], 1) + self.mod
        for b in self.blocks:
            y = b(y, pos)
        y = self.out(self.norm(y[:, tok.shape[1]:]))
        return y.view(B, K // KT, h, w, KT, P, P).permute(0, 1, 4, 2, 5, 3, 6).reshape(B, K, H, W)


class EvTween(nn.Module):
    def __init__(self, scale, steps=16, pretrained=True, amp=True):
        super().__init__()
        self.scale, self.steps, self.amp = scale, steps, amp  # scale: stored curve values x scale have unit spread
        self.enc, self.head = Encoder(), Head()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1), persistent=False)
        if pretrained:
            load_vjepa(self)

    def _ac(self, x):
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp and x.is_cuda)

    def tokens(self, frames):
        # frames (B, 8, 3, H, W) in [0, 1]
        h, w = frames.shape[-2] // P, frames.shape[-1] // P
        with self._ac(frames):
            return self.enc(((frames - self.mean) / self.std).transpose(1, 2), grid(h, w, [0, 1, 2], frames.device))

    def denoise(self, tok, x, s, dt):
        # slots sit 2.5 frames apart, so the gap (1 frame, centred on slot 1) spans 0.4 slots
        h, w = x.shape[-2] // P, x.shape[-1] // P
        t = 1 + ((KT * torch.arange(K // KT) + (KT + 1) / 2) / (K + 1) - 0.5) * 0.4
        with self._ac(x):
            return self.head(tok, x, s, dt, torch.cat([grid(h, w, [0, 1, 2], x.device), grid(h, w, t, x.device)], 1)).float()

    def forward(self, frames, target, dt):
        # flow-matching loss: predict the clean curve from a mix of it and noise
        x1 = target * self.scale
        s = torch.rand(len(x1), device=x1.device)
        xs = torch.lerp(torch.randn_like(x1), x1, s.view(-1, 1, 1, 1))
        return F.mse_loss(self.denoise(self.tokens(frames), xs, s, dt), x1)

    @torch.no_grad()
    def sample(self, tok, dt, x, fuse=lambda v: v):
        # Euler steps from the noise x (B, K, H, W) to a curve; tok: encoder tokens; fuse: joins overlapping tiles each step
        for i in range(self.steps):
            x = x + (fuse(self.denoise(tok, x, torch.full((len(x),), i / self.steps, device=x.device), dt)) - x) / (self.steps - i)
        return x / self.scale


def load_vjepa(m):
    ck = torch.hub.load_state_dict_from_url(VJEPA, map_location="cpu")
    e, p = ({k.replace("module.", "").replace("backbone.", ""): v for k, v in ck[n].items()} for n in ("ema_encoder", "predictor"))
    w = e["patch_embed.proj.weight"]  # (768, 3, 2, 16, 16) -> 8 px: sums of 2 x 2 kernel cells
    w = w.unflatten(-1, (P, 16 // P)).sum(-1).unflatten(-2, (P, 16 // P)).sum(-2)
    sd = {k: v for k, v in e.items() if k.startswith("blocks.")}
    sd.update({"gap.weight": w, "gap.bias": e["patch_embed.proj.bias"], "ctx.bias": e["patch_embed.proj.bias"],
               "ctx.weight": torch.stack([w[:, :, 0], torch.zeros_like(w[:, :, 0]), w[:, :, 1]], 2),  # first and last frame
               "mod": e["video_mod_embed"], "norm.weight": e["norms_block.3.weight"], "norm.bias": e["norms_block.3.bias"]})
    m.enc.load_state_dict(sd)
    names = {"predictor_blocks.": "blocks.", "predictor_norm.": "norm.", "predictor_embed.": "embed.", "video_mod_embed": "mod"}
    sd = {k.replace(a, b): v for k, v in p.items() for a, b in names.items() if k.startswith(a)}
    missing = m.head.load_state_dict(sd, strict=False).missing_keys
    assert all(k.split(".")[0] in ("inp", "out", "time", "cond") for k in missing), missing
