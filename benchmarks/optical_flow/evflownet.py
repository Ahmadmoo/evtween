"""EV-FlowNet (Zhu et al., RSS 2018) in PyTorch, as FracEvent's optical-flow protocol uses it.

Follows the released TensorFlow code (github.com/daniilidis-group/EV-FlowNet, src/model.py, basic_layers.py,
losses.py, EVFlowNet.py):
  * encoder: 4 stride-2 3x3 convolutions (64, 128, 256, 512 channels, TF 'SAME' padding, ReLU);
  * 2 residual blocks of two 3x3 convolutions (512 channels, ReLU), output + input;
  * decoder: 4 stages; each concatenates the matching encoder output (skip), upsamples x2 (nearest neighbour),
    reflect-pads 1 px, 3x3 convolution (256, 128, 64, 32 channels, ReLU), predicts flow with a 1x1 convolution,
    tanh, times 256, and concatenates that flow to the features for the next stage: flow at 1/8, 1/4, 1/2 and
    full resolution; the full-resolution flow is the output;
  * batch norm after every convolution except the flow heads (released default, do_batch_norm = not
    --no_batch_norm; TF momentum 0.99, epsilon 1e-5, gamma initialised to 0.01); weights: TF
    variance_scaling_initializer(factor=0.1) (truncated normal, fan-in), biases 0;
  * loss: photometric + smoothness. Photometric: at every flow scale the previous and next APS frames are
    resized to that scale (bilinear, align_corners), the next frame is warped back with the flow (bilinear,
    zeros outside) and compared with the previous one by the Charbonnier penalty mean((d^2 + eps^2)^alpha),
    alpha = 0.45, eps = 1e-3; the 4 scales are averaged. Smoothness: Charbonnier of the differences to the
    horizontal, vertical and both diagonal neighbours (averaged), summed over the scales, times
    smoothness_weight / 4 (smoothness_weight = 0.5).
Training settings (learning rate, decay, weight decay, gaps, crops, flips, steps) are FracEvent's (Table S8)
and live in train_evflownet.py.
"""
import math

import torch
from torch import nn
import torch.nn.functional as F

BASE = 64
FLOW_SCALE = 256.0       # model.py: predict_flow(...) * 256.
ALPHA, EPS = 0.45, 1e-3  # losses.py: charbonnier_loss(delta, alpha=0.45, epsilon=1e-3)
SMOOTHNESS_WEIGHT = 0.5  # config.py --smoothness_weight; EVFlowNet.py: smoothness *= weight / 4.
INIT_FACTOR = 0.1        # basic_layers.py: variance_scaling_initializer(factor=0.1)


def _init_conv(conv):
    fan_in = conv.in_channels * conv.kernel_size[0] * conv.kernel_size[1]
    std = math.sqrt(1.3 * INIT_FACTOR / fan_in)  # TF truncated-normal variance scaling (fan-in)
    nn.init.trunc_normal_(conv.weight, std=std, a=-2 * std, b=2 * std)
    nn.init.zeros_(conv.bias)


def _same_pad(x, k, s):
    """TF 'SAME' padding (extra pixel at the bottom / right, as TensorFlow does)."""
    pads = []
    for size in (x.shape[-1], x.shape[-2]):
        out = -(-size // s)
        total = max((out - 1) * s + k - size, 0)
        pads += [total // 2, total - total // 2]
    return F.pad(x, pads)


class Conv(nn.Module):
    """general_conv2d: convolution -> batch norm (optional) -> activation."""

    def __init__(self, cin, cout, k=3, stride=1, bn=True, act="relu", padding="same"):
        super().__init__()
        self.k, self.stride, self.padding, self.act = k, stride, padding, act
        self.conv = nn.Conv2d(cin, cout, k, stride, padding=0)
        _init_conv(self.conv)
        self.bn = nn.BatchNorm2d(cout, eps=1e-5, momentum=0.01) if bn else None
        if self.bn is not None:
            nn.init.constant_(self.bn.weight, 0.01)
            nn.init.zeros_(self.bn.bias)

    def forward(self, x):
        if self.padding == "same":
            x = _same_pad(x, self.k, self.stride)
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.act == "relu":
            x = F.relu(x)
        elif self.act == "tanh":
            x = torch.tanh(x)
        return x


class ResBlock(nn.Module):
    def __init__(self, c, bn=True):
        super().__init__()
        self.a, self.b = Conv(c, c, 3, 1, bn), Conv(c, c, 3, 1, bn)

    def forward(self, x):
        return self.b(self.a(x)) + x


class UpConv(nn.Module):
    """upsample_conv2d: nearest x2, reflect pad (k-1)/2, 'VALID' 3x3 convolution."""

    def __init__(self, cin, cout, bn=True):
        super().__init__()
        self.conv = Conv(cin, cout, 3, 1, bn, padding="valid")

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.conv(F.pad(x, (1, 1, 1, 1), mode="reflect"))


class EVFlowNet(nn.Module):
    def __init__(self, in_channels=4, batch_norm=True):
        super().__init__()
        enc = [BASE * 2 ** i for i in range(4)]  # 64, 128, 256, 512
        self.encoder = nn.ModuleList(Conv(cin, c, 3, 2, batch_norm) for cin, c in zip([in_channels, *enc], enc))
        self.res = nn.ModuleList(ResBlock(enc[-1], batch_norm) for _ in range(2))
        dec = [BASE * 4, BASE * 2, BASE, BASE // 2]  # 256, 128, 64, 32
        self.decoder, self.flow = nn.ModuleList(), nn.ModuleList()
        feat = enc[-1]
        for i, c in enumerate(dec):
            self.decoder.append(UpConv(feat + enc[3 - i], c, batch_norm))
            self.flow.append(Conv(c, 2, 1, 1, bn=False, act="tanh"))
            feat = c + 2

    def forward(self, x):
        """x: (B, 4, H, W) event image -> [flow at 1/8, 1/4, 1/2, 1] in pixels of each scale, (B, 2, h, w)."""
        skips = []
        for layer in self.encoder:
            x = layer(x)
            skips.append(x)
        for block in self.res:
            x = block(x)
        flows = []
        for i, (up, head) in enumerate(zip(self.decoder, self.flow)):
            x = up(torch.cat([x, skips[3 - i]], 1))
            # flow heads in fp32 even under bf16 autocast: tanh x 256 in bf16 would round flows of ~100 px to 0.5 px
            with torch.autocast(x.device.type, enabled=False):
                f = head(x.float()) * FLOW_SCALE
            flows.append(f)
            x = torch.cat([x, f.to(x.dtype)], 1)
        return flows


# ------------------------------------------------------------------------------------------- loss

def charbonnier(delta, alpha=ALPHA, eps=EPS):
    return torch.mean((delta ** 2 + eps ** 2) ** alpha)


def warp(img, flow):
    """img sampled at x + flow (bilinear, zeros outside): the next frame brought back to the previous one."""
    _, _, h, w = flow.shape
    ys, xs = torch.meshgrid(torch.arange(h, device=flow.device, dtype=flow.dtype),
                            torch.arange(w, device=flow.device, dtype=flow.dtype), indexing="ij")
    gx = (xs + flow[:, 0]) * (2.0 / max(w - 1, 1)) - 1
    gy = (ys + flow[:, 1]) * (2.0 / max(h - 1, 1)) - 1
    return F.grid_sample(img, torch.stack([gx, gy], -1), mode="bilinear", padding_mode="zeros",
                         align_corners=True)


def photometric_loss(prev, nxt, flows):
    """prev, nxt: (B, 1, H, W) APS frames in 0-255."""
    total = 0.0
    for f in flows:
        size = tuple(f.shape[-2:])
        p = F.interpolate(prev, size=size, mode="bilinear", align_corners=True)
        n = F.interpolate(nxt, size=size, mode="bilinear", align_corners=True)
        total = total + charbonnier(warp(n, f) - p)
    return total / len(flows)


def smoothness_loss(flows, weight=SMOOTHNESS_WEIGHT):
    total = 0.0
    for f in flows:
        total = total + (charbonnier(f[..., :, :-1] - f[..., :, 1:]) + charbonnier(f[..., :-1, :] - f[..., 1:, :]) +
                         charbonnier(f[..., :-1, :-1] - f[..., 1:, 1:]) +
                         charbonnier(f[..., 1:, :-1] - f[..., :-1, 1:])) / 4
    return total * weight / 4


# ------------------------------------------------------------------------------------------- event images

def event_images(x, y, t, on, batch, n, h, w):
    """(n, 4, h, w) event images on the device of the inputs: ON count, OFF count, latest ON / OFF time.

    x, y: pixel indices, t: time channel value (already normalised), on: bool, batch: sample index of each event.
    """
    ch = (~on).long()
    idx = ((batch.long() * 2 + ch) * h + y.long()) * w + x.long()
    size = n * 2 * h * w
    counts = torch.bincount(idx, minlength=size).to(torch.float32)
    times = torch.zeros(size, device=idx.device, dtype=torch.float32)
    if idx.numel():
        times.scatter_reduce_(0, idx, t.to(torch.float32), reduce="amax", include_self=True)
    return torch.cat([counts.view(n, 2, h, w), times.view(n, 2, h, w)], 1)


def collate_events(samples, device):
    """Concatenate the events of a list of samples (dicts with x, y, t, on) into device tensors + batch index."""
    import numpy as np
    sizes = [len(s["x"]) for s in samples]
    cat = {k: torch.from_numpy(np.concatenate([np.asarray(s[k]) for s in samples]) if samples else np.zeros(0))
           for k in ("x", "y", "t", "on")}
    batch = torch.repeat_interleave(torch.arange(len(samples)), torch.tensor(sizes, dtype=torch.long))
    return {k: v.to(device, non_blocking=True) for k, v in dict(cat, batch=batch).items()}


# ------------------------------------------------------------------------------------------- checkpoints

def save_checkpoint(path, model, config, step, optimizer=None):
    state = dict(model=model.state_dict(), config=config, step=step, version=1)
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    tmp = str(path) + ".tmp"
    torch.save(state, tmp)
    import os
    os.replace(tmp, path)


def read_checkpoint(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # torch < 1.13
        return torch.load(path, map_location="cpu")


def load_model(path, device="cpu"):
    """(model in eval mode, checkpoint config, step)."""
    ckpt = read_checkpoint(path)
    cfg = ckpt.get("config", {})
    model = EVFlowNet(batch_norm=cfg.get("batch_norm", True))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), cfg, ckpt.get("step")


class Predictor:
    """Frozen EV-FlowNet for evaluation: full-frame event images -> central 256 x 256 crop -> full-res flow."""

    def __init__(self, checkpoint, device="cuda:0", amp=True):
        self.device = torch.device(device)
        self.model, self.config, self.step = load_model(checkpoint, self.device)
        self.amp = amp and self.device.type == "cuda"

    @torch.no_grad()
    def __call__(self, items, h, w, top, left, crop):
        """items: list of dicts (x, y, t, on) in full-frame pixels -> numpy (N, 2, crop, crop) flow."""
        import numpy as np
        if not items:
            return np.zeros((0, 2, crop, crop), np.float32)
        ev = collate_events(items, self.device)
        img = event_images(ev["x"], ev["y"], ev["t"], ev["on"], ev["batch"], len(items), h, w)
        img = img[:, :, top:top + crop, left:left + crop].contiguous()
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            flow = self.model(img)[-1]
        return flow.float().cpu().numpy()
