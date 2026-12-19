# evtween v11

Video in, continuous-time events out. One network turns 8 frames into a brightness curve for every pixel. A fixed readout turns the curve into events. The network never sees events.

`v11` is a redesign, not a patch of `v9.23`: no teacher network, no learned event generator, no per-dataset part in the network, one loss.

```
TRAIN  real events + frames (I0, hidden frames, I1) ──> formula ──> target curve (32 values per pixel)
       8 frames (3 before I0 | I0, I1 | 3 after I1) ──> encoder ──> flow-matching head ──> curve      loss: MSE to the target
TEST   video ──> encoder ──> head (16 Euler steps) ──> curve ──> readout (thresholds, dead time) ──> events
```

---

## 1. Parts

| Part | What it is | File |
|---|---|---|
| Encoder | V-JEPA 2.1 ViT-B, fine-tuned. Three slots in one pass: 3 frames before I0, the pair I0 I1, 3 frames after I1. 8 px tokens. The pair uses V-JEPA's tokenizer (16 px kernel summed to 8 px); the 3-frame slots share a new one that starts from it | `model.py` |
| Head | V-JEPA's predictor (12 blocks, width 384) as a flow-matching denoiser. Noisy curve tokens (8 × 8 px × 4 values) stand where its mask tokens stood. It predicts the clean curve | `model.py` |
| Curve | Per pixel, log brightness over the gap, `L = log(Y + 0.01)`, `Y` linear light. Stored: 32 values = the curve minus the straight line I0 → I1, at 32 even times inside the gap. All zeros is ESIM's path | `camera.py` |
| Target | No network. Straight lines through every real frame of the gap, plus the event sum `E`, minus the straight lines through `E` at the frame times. `E` moves one threshold per event, spread since the pixel's previous event. The curve equals every real frame. A sequence without events gives the frame part alone | `camera.target` |
| Readout | A pixel fires when the curve is one threshold away from its reference. It is then blind for the dead time and takes the curve's value at wake-up as the new reference. Exact crossing times | `camera.Camera` |
| Camera numbers | `c_on`, `c_off`, `dead` per dataset, measured from its train split and saved as `<root>/camera.yaml`. None is learned | `camera.measure` |

---

## 2. Run

Data layout and converters are those of `v9.23` (`HQ-EVFI/`, `BS-ERGB/`, `EDS/`, `check_data.py`). A dataset without `ev_*.npy` files is video only and trains with the others.

```bash
pip install -r requirements.txt

python camera.py config.yaml                 # 1. measure c_on, c_off, dead per event dataset -> <root>/camera.yaml
python check.py config.yaml                  # 2. checks without a network (below); put the printed model.scale in config.yaml
python train.py config.yaml                  # 3. train; torchrun --nproc_per_node 4 train.py config.yaml for 4 GPUs
python generate.py --seq DIR --ckpt runs/v11/last.pt --camera data/hqevfi/camera.yaml --gamma 1.0     # 4. video -> events.npz
python generate.py --seq DIR --camera data/hqevfi/camera.yaml --gamma 1.0     # no --ckpt: events of the target curve itself
```

- Every command takes dotted overrides after the config: `train.batch=4 data.workers=16`.
- `generate.py --skip n` leaves n frames out between I0 and I1.
- Full frames are sampled in tiles of the training crop that are joined at every sampler step.

---

## 3. Checks without a network

`check.py` prints one line per event dataset and gap length (native, 50 ms, 100 ms):

| Number | Meaning | Want |
|---|---|---|
| `pairs` | Share of real events with an opposite event at the same pixel closer than one curve step. 32 values cannot hold them | Small. If large at long gaps, raise `K` in `camera.py` |
| `count` | Events of the target curve through the readout / real events | Near 1 |
| `ON %` | Of those events, next to the real ones | Close |
| `scale` | 1 / spread of the stored values; the last line gives the value for `model.scale` | — |

`generate.py` without `--ckpt` writes the target curve's events for a whole sequence. Score that file with the usual metrics: the network cannot be better than its target.

---

## 4. Training log

```
step 50 loss 0.6296 gn 0.05 lr 9.9e-04 | 17.1 samples/s ETA 0:03:31
val loss 0.1266 count 0.979 ON % 49.0 (target 49.6)
```

`val` uses the EMA weights on fixed samples: the loss, then the events of the sampled curve against the events of the target curve, both through the readout at the config's thresholds. `count` below 1 means the network's curve moves too little.

---

## 5. Config

| Key | Meaning |
|---|---|
| `data.sets` | `root`, `gamma` (PNG value^gamma = linear light), `weight` (share of samples). Every batch mixes all sets |
| `data.gap_ms` | Each sample draws its own gap in this range, in whole frame steps |
| `model.scale` | Brings the stored values to unit spread (from `check.py`) |
| `model.steps` | Euler steps of the sampler |
| `camera` | Readout numbers when `generate.py` gets no `--camera` |
| `train.batch`, `train.accum` | Samples per GPU step, steps per update |
| `train.enc_lr` | Learning rate of the pretrained encoder, × `train.lr` |
| `train.ema` | Decay of the weights used for validation and generation |

---

## 6. Status

Tested on CPU with toy data (`toy_data.py`):

- The transformer blocks and the weight loading give the official V-JEPA 2.1 code's outputs (difference 1e-6, random weights).
- Target curve → readout gives back the toy camera's events: count 1.00 to 1.02, ON % within 1 point, with the camera's true numbers.
- `camera.py`, `check.py`, `train.py` (also 2 processes and resume, with a small stand-in network), `generate.py` with and without a checkpoint.

Not tested: the real V-JEPA weights, a GPU, real datasets, speed and memory at full size.

Not in this version: noise events and threshold jitter in the readout, resize and frame-noise augmentation, a teacher network. Each waits for a check that asks for it.
