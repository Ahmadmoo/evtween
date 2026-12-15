# evtween

Continuous-time event generation from RGB video, **learned from real events**.

Frames show the endpoints of a motion; events show the path between them.
`v10` keeps the whole `v9.23` RGB model frozen: image side, guesser (one note drawn per gap), motion, visibility and
brightness mapping. They give a raw log-brightness path `L(u)` per pixel and gap. A new **passage decoder** adds up to two
short signed changes of log brightness at each pixel, `U = L + r`, with `r = 0` at both frames. A **fixed camera**
(thresholds, refractory period and background from a frozen profile, nothing learned) turns `U` into events at exact
threshold crossings. At test time only RGB is needed.

```
TRAIN (the passage decoder only; v9.23 frozen)
 context frames, I0, I1 ──> v9.23 (image side, guesser: one note per gap, decoder) ──> raw path L(u), backward flows F0, F1
 L at u = 0, 1/4, 1/2, 3/4, 1 + code (F, note) + gap length ──> tokens (8x8 px) ──┐
 I0, I1 ──> shared 8x8 conv ──> features, sampled along F0, F1 at u = 1/8 ... 7/8 ─┴─> passage decoder ──> 2 passages / px
 U = L + r at the real events ──> event term;   U between a pixel's events ──> quiet term

TEST
 video ──> v9.23 ──> L ──> passage decoder ──> U = L + r ──> fixed camera (exact crossings, background, dead time) ──> events
```

### This version (`v10`)

A new event stage on the frozen `v9.23`. Why: in the DSEC diagnostics the gap to ESIM and EVIS-Core came from
**spatial support**, not from event count, timing or background. At 6–11 px from gap-end
activity, recall was 0.04 for `v9.23`, 0.16 for ESIM and 0.26 for EVIS-Core. Slope residuals made 85% of the events, and a
residual rate tied to the path slope cannot fire where the rendered path leaves no trace. On `zurich_city_13_a` the same
`v9.23` path read out by ESIM cut count-matched E-RAFT EPE from 2.26 to 1.49 px. So `v10` changes the readout and adds a
learned correction, and keeps them apart (runs B and D below).

| Part | `v10` |
|---|---|
| Frozen | All of `v9.23` that generation uses. No gradient reaches it. The note is drawn once per gap and reused by every query and paired ablation |
| Not used | Tube, slope (residual) events, learned background, inverse-Gaussian thresholds, note writer |
| Signal | `U(u) = L(u) + Σ_k A_k φ(u; a_k, m_k, b_k)`, k = 1, 2. `φ`: asymmetric triangle, 0 outside (a, b), 1 at m. Per passage 4 raw values `(A, z1, z2, z3)`: `(d0, d1, d2, d3) = softmax(z1, z2, z3, 0)`, `(a, m, b) = (d0, d0+d1, d0+d1+d2)`, FP32. So `r(0) = r(1) = 0`. Passages may overlap; their order means nothing. A large passage can cross several thresholds; the net change between the frames stays `v9.23`'s |
| Passage decoder | `model.PassageDecoder`, 3.8M parameters: one spatial Transformer pass per gap (below) |
| Camera | `physics.Camera`: fixed `C+`, `C−`, refractory period `ρ`, background `ν+`, `ν−` per dataset (`camera.py`) |
| Supervision | `U` at the real event times (event term) and between them (quiet term). Real events never enter the inference path |
| Data | HQ-EVFI, BS-ERGB, EDS. Clips of 1 warm-up + 4 scored gaps; longer gaps (skips up to 50–100 ms), 50–70 ms drawn 3× as often |

#### Passage decoder (`model.PassageDecoder`)

| Stage | What it does |
|---|---|
| Tokens | One per 8×8 px. The 4 successive differences of `L` at u = 0, 1/4, 1/2, 3/4, 1 over the token's 64 pixels (256 values) → linear to width 256, + linear of the code `z` (`F` and the drawn note, on the 8 px code grid) + linear of a Fourier embedding of log gap length (s) |
| Endpoint features | I0 and I1, each through the same 8×8 stride-8 conv to 256 channels. Only cross-attention reads them |
| Blocks | 4 pre-norm blocks, width 256, 8 heads, MLP ×4. Self-attention in 8×8-token windows; blocks 2 and 4 shift them by half a window. Padding is masked as keys and cut off at the output |
| Motion guidance | Blocks 2 and 4: per head one sample in each endpoint's features at each anchor u = 1/8, 3/8, 5/8, 7/8 (8 samples), at `x + F_i(x, u_j)` (`v9.23`'s backward flow, averaged over the token, in feature-grid units) + a learned 2-D offset; weights from the query, softmax over the 8 samples of a head. Offsets and weights start at 0 |
| Output | 256 → 512 per token = 64 px × 2 passages × 4 values, back to `(B, H, W, 2, 4)`: each sensor pixel gets its own passages |
| Start | Amplitude weights N(0, 1e-3), time weights N(0, 1e-2). Time biases give a = 0.05, m = 1/3 (passage 1) or 2/3 (passage 2), b = 0.95 |
| Precision | bf16 autocast on GPU for the network, activation checkpointing per block; passage geometry, thresholds and losses in FP32, readout in FP64 |

#### Camera readout (`physics.Camera`, `camera.py`)

- Profile per dataset (`cameras/<name>.yaml`, frozen before training): `pos_thres`, `neg_thres` (log units), `refractory_period_s`,
  `background_on_hz`, `background_off_hz` (events per live pixel-second), and a `source` note for each.
  `camera.py` writes them from the base checkpoint: thresholds = `v9.23`'s fit from frame differences and counts (labelled
  an estimate), `ρ` = `sensor.refractory_period_s` (labelled a test value until verified for the camera), background from a
  quiet recording of that camera (`quiet=NAME:SEQ`), else 0 and marked missing. Never fit a profile on a scored test sequence.
- `R = U(0)` once per sequence. The reference, the last kept event time and the random state carry across gaps.
- Knots: `L` on a uniform grid of at least 128 steps (finer where the path is fast: `v9.23`'s rule, up to `--max-steps`),
  merged with each pixel's 6 passage breakpoints. `U` is linear between knots, so no short pulse is lost.
- Per segment every level `R + j C+` (rising) or `R − j C−` (falling) reached in (t_a, t_b] gives a contrast candidate at the
  exact linear crossing time, and `R` moves to that level. A flat segment gives none; a shared boundary counts once.
- Background: Poisson candidates at `ν+`, `ν−`; they never move `R`. Both sources are merged in time order per pixel,
  contrast first at exact ties.
- Dead time (non-paralyzable, as `v9.23`): a candidate is kept if it comes at least `ρ` after the pixel's last kept event.
  A dropped crossing still moves `R`.
- Output: `t` in s as float64 (continuous, before any output clock), `x`, `y`, `p`, and `s` (0 contrast, 1 background).

#### Losses (`losses.py`)

| Term | Definition |
|---|---|
| `event` | Consecutive real events of a pixel: `e_i = p_i (U(t_i) − U(t_{i−1})) / C_{p_i} − 1`, Huber at 1 threshold. Events of the warm-up gap are only predecessors (no gradient); a pixel's first event in the clip has no reference and is skipped. Both evaluations keep gradients inside the scored gaps |
| `quiet` | Per live interval (between a pixel's events, `loss.guard_s` = 0.5 ms off each event, ≥ `ρ`, so dead windows are out; the tail after the last event counts): the largest `h = [D/C+ − 1]+ + [−D/C− − 1]+`, `D = U(s) − U(t_prev)`, over the knots (grid and passage breakpoints) and the interval ends. A pixel with no event in the clip: `[(max U − min U)/(C+ + C−) − 1]+`. Huber at 1, mean. `loss.quiet_pixels` random pixels per clip |
| Total | `event + quiet`, separate means, weight 1 each. A term with nothing to score adds 0, and the batch is printed |

#### Data and training

- `data.ClipDataset`: contiguous clips of 5 gaps at one stride, the first gap a warm-up. Same crop, flip and camera for the
  whole clip. Context frames at the gap's own stride (as `v9.23`). Times from `frame_ts.npy`, relative to the clip start, float64.
  A timestamp on a frame belongs to the gap that starts there. Native resolution: crops only, no resizing.
- Skips (inclusive): HQ-EVFI 0–9 (~7–70 ms), EDS 0–4 (~13–67 ms), BS-ERGB 0–1 (~36–100 ms). Every batch: one dataset (∝ `weight`),
  one skip; skips whose gap (median frame interval × stride) lies in 50–70 ms are drawn 3× as often (`data.FOCUS`).
  Validation runs at both ends of each skip range, so BS-ERGB skip 1 (above 70 ms) has its own line. To measure the
  sensitivity to those gaps, train again with `data.sets.bsergb.skip=[0,0]`.
- Quiet clips: 25% of training crops are taken as they come; the rest retry (up to 10 times) for at least `data.min_events` events.
- AdamW 2e-4 (wd 0.05), 1k warm-up steps, cosine to 1% at 30k, gradient clip 1, 4 clips (20 gaps) per GPU. Every 1k steps:
  `last.pt`, `snap_<k>k.pt` and a validation line per dataset and skip end.

#### Runs

| Run | What | How |
|---|---|---|
| A | `v9.23` unchanged | The `v9.23` branch's `generate.py`, seeds 0, 1, 2 (also the selection reference) |
| B | Raw `L`, fixed camera, `r = 0` | `generate.py` without `--decoder` |
| C | Passages fitted straight to the real events of a few validation clips, 1, 2, 4, 8 per pixel (0 = raw path) | `fit.py`. Privileged access to events: keep it out of every ranking |
| D | The trained two-passage decoder, same camera as B | `train.py`, then `generate.py --decoder` |
| E | D with the sampling offsets fixed at 0 (flow centres kept) | Retrain D after a one-line edit: in `MotionCross.forward`, `self.off(q)` → `0 * self.off(q)`; `train.out=runs/v10_e` |
| F | D replayed without background | `generate.py --decoder ... --set background_on_hz=0 background_off_hz=0` |

Compare B with A for the readout and D with B for the network. If D raises event counts but not distinct-pixel
coverage, the main question stays open.

#### Checkpoint selection (`coverage.py`)

On source validation sequences, before any downstream score. Per pixel-gap (distinct pixels: repeats add nothing):

- Coverage: recall of real-active pixels 3–5, 6–11 and 3–11 px from gap-end activity (Euclidean, native grid).
- Precision: share of generated active pixel-gaps that are real-active, overall and in the band; false positives in quiet
  regions (no real event of the gap within 11 px).
- Ordered pairs: real pixel-gaps with exactly one ON and one OFF; the generated pixel-gap must have the same two in the
  same order. Precision, recall and F1 for ON→OFF and OFF→ON; median timing error of correctly ordered pairs; native pairs too.
- Count matching per gap and polarity: budget = min(real, reference seed 0); if any run falls below it (`deficit`), every
  run uses the shared feasible budget. Uniform thinning without replacement, 3 seeds. The real stream is never thinned.
  `retained` and the share of zero budgets are reported with the native scores.
- Rule: average over seeds within a sequence, then over sequences. A candidate qualifies if its precision and mean
  pair F1 drop, and its native count error `|N_gen/N_real − 1|` rises, by no more than the range over the three
  reference seeds. Among those, the highest band recall wins; differences within the reference range are ties, broken by
  pair F1, then precision. None qualifies: keep the reference. Sequences with no real events print events per second.
- P25 and Chamfer: audit only, not computed here.

#### Checks (`check.py`, CPU, test values `C± = 0.20`, `ρ = 123 µs`; no calibration)

| Test | Result |
|---|---|
| Triangular pulses ±0.30: 5 widths 0.5–5 ms × 4 onsets × 2 signs × base grids 128 and 256 | 80/80 ordered pairs; ON at w/3 after arrival, OFF at departure |
| Ramps ±1.0 over 100 ms, split over two gaps | Five crossings at 20, 40, 60, 80, 100 ms each way |
| Flat path, subthreshold pulse, reference across gaps, exact boundary | No events / one event / counted once |
| Refractory: two crossings 36 µs apart | Second dropped; the reference still moves |
| Unequal thresholds C+ 0.2, C− 0.3 | +0.30 pulse: one ON; −0.45 pulse: OFF at −0.30, ON on the way back |
| 300 random paths × 3 gaps with random overlapping passages, chunks of 64 px, ρ = 0 and 123 µs | `U` linear between merged knots (max deviation < 1e-12); 4,796 events equal a scalar float64 reference within 1e-9 s |
| 10,000 random passage sets | Knots ordered, `r = 0` at both frames; coincident knots (FP32) 0% at logit scale 2, 0.22% at scale 3 |
| Background 40 / 60 Hz | 15,887 ON / 23,936 OFF vs 16,000 / 24,000; reference unmoved; dead time kept |
| One ramp in gaps of 20, 50, 30 ms | Same crossings as in one 100 ms gap |
| Losses on a path and its own exact events | 6e-14 (event), 2e-14 (quiet); 0.86 / 1.26 with random passages; gradients finite |

Toy runs (tiny random base, `backbone: none`): `camera.py` → `train.py` (1 process and 2-process DDP) → `generate.py`
(runs B, D, F; grid 128 vs 256) → `coverage.py` → `fit.py`. Grid 256 moved band recall by 0.0001 and left precision unchanged.

#### My choices (not fixed by the design; check them)

- **Gap-end activity** (`coverage.END`): real events in the first or last 10% of the gap (5 ms of a 50 ms gap). A placeholder:
  replace it with the `v9.23` diagnostic definition before selecting checkpoints.
- 3× weight for 50–70 ms gaps; quiet term on 4,096 random pixels per clip; guard 0.5 ms; burst = predecessor less than 1 ms
  before (validation only); Fourier embedding of log gap length.
- Run C: Adam, lr 0.05, 400 steps per batch and K; K passages start with peaks at k/(K+1).
- In-loop validation reads `L` on the 128-step training grid; `generate.py` refines it.

Not tested: real data, the real `v9.23` checkpoint and ViT-B weights, GPU speed and memory.

### `v9.23` (the frozen base; separate branch)

`v9.11` fine-tuned (from `snap_48k.pt`, every part loads, 15k steps) with the sensor's refractory period (123 µs,
`sensor.refractory_period_s`) in **training** as well as in generation. In `v9.2`–`v9.22` it was only in the samplers, so the
decoder never learned that the events it makes inside a pixel's dead time are lost (it undercounts once they are dropped).
Now the training sensor has it too, with no new loss and no new model part:
- expected counts (x-t, PMSE, look / EMD losses, validation counts): per grid step a pixel firing at rate `r` keeps
  `r / (1 + r R)` (non-paralyzable dead time, `losses.dead`): normal rates barely change, bursts are cut as the sampler cuts them;
- likelihood: the residual events' expected count leaves out the dead window after each real event (`losses.dead_windows`;
  exact for the Poisson part). The crossing part is unchanged (real events almost never come within 123 µs of each other).

Losses and weights as `v9.11` (look on the guess path at full weight).

### `v9.2` (separate branch)

`v9.11` fine-tuned, with a pixel refractory period in the sensor and the look loss on the guess path back at `v9.1`'s weight.
Why: `v9.11`'s HQ-EVFI PMSE came almost all from one sequence (2024-02-28-14-59, first ~18 frame pairs: a dark shirt moving
fast), where its slope events ran at ~4x the real count, in bursts no camera can fire.

| Change | v9.11 | v9.2 | Why |
|---|---|---|---|
| Refractory period | None (since `v8`) | `sensor.refractory_period_s` 123 µs, every dataset, generation only: after any event (crossing, slope, background) a pixel fires nothing for 123 µs; events inside are dropped (non-paralyzable, carried across gaps; `physics.Simulator.refractory`, also in `tools/fast_sim.py`). `--set refractory_period_s=0` turns it off | The real cameras almost never fire a pixel twice that fast (share of same-pixel intervals below 123 µs in the train splits: HQ-EVFI ~0.03%, BS-ERGB 0.1%, EDS ~0.003%); `v9.11` did on fast dark texture (29% of its intervals under 100 µs on 2024-02-28-14-59). On `v9.11`'s saved HQ-EVFI test events: PMSE-2 0.094 → 0.051, IEI 0.170 → 0.142, Chamfer 1.360 → 1.369 |
| Look loss on the guess path | Full weight (`loss.look`) | `loss.look_guess` 0.1 (`v9.1`'s `loss.guess` × `loss.look`) | Nothing in training holds the slope-event gain on fast dark texture: it drifted up in `v9.11`'s second half (expected events ×1.5 at 34k → ×4.4 at 48k on 2024-02-28-14-59's first pairs; normal scenes stay ×1.0–1.2), and `v9.1`'s weights brought `v9`'s down (×2.0 → ×1.3) |
| Training | From `v9` 52k, image side fresh, 50k steps | Fine-tune from `v9.11` `snap_48k.pt`, every part loads (`train.init_skip: []`), 8k steps, peak lr 1e-4, 500 warmup, KL at full weight from the start (`loss.kl_warmup=0`) | The rest of `v9.11` is the best model so far |

Tried and dropped: a cap on kappa at its training range. On training crops kappa already reaches its bound (99.9th
percentile 26.6 of a 29.8 maximum), so a cap there would remove 0.1% of the burst's slope events (`tools/kappa_stats.py`).

```bash
sbatch train_v9.2.sbatch          # 2 H100, 8k steps from v9.11 snap_48k -> runs/v9.2 (snap_<k>k.pt kept)
sbatch smoke_v9.2.sbatch          # A100: refractory in both samplers + a few training steps
```

### `v9.11` (separate branch)

`v9.1` with a smaller video backbone tuned with LoRA, an image side that starts fresh, and the look loss at full weight on the output.

| Change | v9.1 | v9.11 | Why |
|---|---|---|---|
| Backbone | V-JEPA 2.1 ViT-L/16: 305M parameters, 1024 channels, 24 blocks | V-JEPA 2.1 ViT-B/16: 87M, 768, 12. Same family (distilled from ViT-G, 384 px, patch 16, tubelet 2), loaded with the authors' code (`vjepa2_1_vit_base_384`, `vjepa2_1_vitb_dist_vitG_384.pt`) | Cheaper to run and to tune |
| LoRA | Off (`model.lora_rank` 0): the backbone is fixed | Rank 16 on the attention (`qkv`, `proj`) of the last 8 of 12 blocks (0.59M numbers), trained from step 0 with every other part | The backbone's features adapt to what the event losses need, not only the head on top of them |
| Image side at `train.init` | Loaded | Starts fresh (`student` with its pixel branch, `to_z`); the decoder, note writer, guesser and sensor parts load | The old head was trained on ViT-L features; the image side learns the ViT-B + LoRA features from the start |
| `look` on the guess path | × `loss.guess`: 0.1 | Full weight: 1.0 | The guess path is the output. In v9.1 about 90% of the look loss trained the note path, and the guess path's look stayed flat on val |
| Val log | – | `count`, `count_guess`: expected ÷ real events; `on`, `on_guess`, `on_real`: ON share (%) | The count and the ON share show in the log, not only in a separate check |

- **LoRA.** `W x + B A x` with `B` starting at 0, so the backbone starts unchanged. Learning rate `train.lora_lr` × `train.lr` (5 × 2e-4 = 1e-3), no weight decay, same warm-up and schedule as the rest. Gradients reach only the 8 LoRA blocks; the first 4 store nothing. Checkpoints keep the LoRA weights, not the frozen ones.
- **Image-side input layer** (`student.inp`) reads 4 × 768 channels (1.2M parameters at `pred_dim` 384, was 1.6M).
- **Starting point.** With `train.init` (a `v9` or `v9.1` checkpoint) the image side starts fresh and LoRA starts as no change; every other part loads. Without `train.init` everything starts fresh. A resume (`train.out/last.pt`) loads everything, the image side too. The KL weight rises again from 0 over `loss.kl_warmup`. In the first steps the gradients into LoRA come from a random head; `B = 0` and the 2000-step warm-up keep those early changes small.
- **`look` on the guess path** has no count in it (each image is scaled to mass 1). Like every per-draw loss on the guess path, it pushes the guesser toward one best note per scene, so draws vary less and the count may drop a little.
- **`count`, `on`** are the expected events of the val crops (crossings, slope and background events), one fixed draw per path: close to, not the same as, the sampled counts of the eval.

```bash
torchrun --nproc_per_node 4 train.py train.init=runs/v9.1/last.pt train.out=runs/v9.11
```

Checks (CPU, toy; ViT-B built from the authors' repo with random weights, since the checkpoint host isn't reachable from here):
- LoRA: 32 tensors in blocks 5–12, 589,824 numbers, in their own optimizer group (× 5, no weight decay). `B` moves off 0 from the first steps (mean |B| 0.0036 after 6 steps); none of the 158 frozen backbone tensors change. The checkpoint holds the LoRA weights and no frozen backbone weights; resume and reload give back the same LoRA weights; DDP (2 processes), `generate.py` and `check.py` run.
- Init from a toy `v9.1` checkpoint: the note writer, guesser and decoder load (within 2e-12 after one step at lr 1e-12); every `student.*` and `to_z` tensor differs (fresh).
- The training loss equals the weighted sum with `look_guess` at 1.0 (3.0704), not at 0.1 (2.8560).
- Val on the toy `v9.1` checkpoint: `count` 0.94, `count_guess` 0.94, `on` 39.3 %, `on_guess` 39.4 %, `on_real` 40.8 %.

### `v9.1` (separate branch)

Built from `v9`, after its first real run (step 52k): by far the best version, with two things left, the count and the ON share.
A check on 60 pairs showed the count is lost in the guesser, not in the decoder or the event model. With the writer's note the decoder gives 1.00–1.07× the real events; with the guesser's it gives 0.91–0.99×, lower on almost every pair (19 of 20 on EDS). The guesser's mean gives the same count as its draws: it has narrowed to an average note, and an average note decodes to a weaker stream (v8.3's average code, on a small scale). Two causes: the event losses on the guess path punish noisy draws, so its spread shrinks; and the KL is cheap (about 0.023 nats per pixel for a note that buys 0.36–0.67 in `nll`), so the writer keeps adding what the guesser cannot follow (`gap` grew from 0.13–0.22 to 0.18–0.34).

| Change | v9 | v9.1 | Why |
|---|---|---|---|
| `loss.kl` | 1 | 5 | The writer keeps what the guesser can follow; the KL widens the guesser's spread |
| `loss.guess` | 0.3 | 0.1 | Less push to shrink the guesser's spread to its mean |
| `loss.look` | – | 1.0 | L1 of the whole gap's ON and OFF images, each scaled to mass 1 (ON and OFF together, so the ON share counts), blurred at 1, 2, 4 px. Where the model is unsure the L1 favours no events, so the images get clean edges and empty background; the blur makes a 1–2 px shift cheap. Computed with the earth mover's terms (`shape_loss`, one count pass), on both paths |

Fine-tune from a v9 checkpoint (the KL weight rises again over `loss.kl_warmup` steps). A second run with `loss.kl=20` brackets the KL weight:

```bash
torchrun --nproc_per_node 4 train.py train.init=runs/v9/last.pt train.out=runs/v9.1
torchrun --nproc_per_node 4 train.py train.init=runs/v9/last.pt loss.kl=20 train.out=runs/v9.1_kl20
```

Watch: guesser mean vs draws (counts and pictures should now differ between seeds), guess ÷ note counts (closer to 1), `gap` and `kl_number` (down), `look_guess` (down). The note path's `nll` rises: expected. A draw is one plausible note scored against one real stream, so judge `nll_guess` and Chamfer after the pictures and the counts.

Toy check (CPU; 500 steps from the same v9 toy checkpoint, v9 settings vs v9.1 settings): `gap` 0.0069 → 0.0006 and `kl_number` 0.17 → 0.10 (skip 3); the guesser's spread a little wider (log spread −1.34 → −1.31, draw-to-draw change of the whole-gap images 2.3% → 2.7%); `nll_guess` 0.767 → 0.791 (+3%), the price of the tighter KL and the new term. The toy cannot show the count effect: there the guesser loses nothing (note path 0.91×, guess path 0.91×, guesser mean 0.91× in both runs).

Real run (fine-tune from v9, to step 10k): the KL did what it was set to do (`kl_number` 1.0–1.3 → 0.6–0.65 by step 6k), but `gap` didn't shrink: 0.23–0.42, above v9's end, with less than half of v9's note information. So the gap isn't about how much the note holds; it grows as the decoder relies more on the exact note, and only the guess path (cut to 0.1 here) trains it to work with a guessed one. `look` improved 2–4% on the note path and stayed flat on the guess path. At step 6k the guess path gave 1.02 / 1.06 / 0.98 × the real count, because the note path rose too: guess ÷ note didn't change.

### `v9` (separate branch)

Built from `v8.3`, for edges that came out as dots with mixed ON and OFF and holes, while the v8.3 teacher's were sharp. Two causes in the v8.3 structure:

1. The teacher saw the events and I0, I1, and the decoder saw I0, I1 too, so the teacher's code carried what the events show **beyond** the frames: exactly what the student cannot know. Trained with MSE (`jepa`) to hit that code, the student gave the **average** of the possible codes.
2. The decoder was trained on teacher codes only, then frozen. It never saw a student code, and an average code decodes to a mix of the possible streams: weak rates in every possible place (dots), ON and OFF together, and flat paths where the possibilities disagree (holes).

| Change | v8.3 | v9 | Why |
|---|---|---|---|
| Structure | Teacher code `z` (128 per 8×8 px) from events + I0, I1; student predicts it (`jepa`, MSE); two stages | Image side `F` (frames only, trained by the event losses, no teacher target) + a **note** (16 numbers per 32×32 px): note writer (events + `F`, training) and guesser (`F` alone) give its mean and spread, a KL apart; the decoder gets `F` and one draw of the note. One stage | Event information reaches the decoder only through the small, KL-priced note, so everything the frames can give must come through `F`. What they can't give is drawn by the guesser, not averaged: one plausible stream per draw |
| Decoder | Trained with teacher codes, frozen for the student | Trained in the same stage on `F` and on both notes (the guess path at `loss.guess` = 0.3 × the event losses) | It is trained on the codes it gets at test |
| Note writer's input | Events + I0, I1 | Events + `F` (no gradient into `F`) | It needs what the image side already knows, so the note carries only what `F` lacks |
| Image side | V-JEPA tokens (16 px) + head | + pixel branch: I0, I1 through a conv encoder to the code grid, + 2 blocks (last layer at 0) | The guesser sees only `F`; without pixel detail it can't tell where the edges are inside a 32 px block |
| `loss.emd` | t, x, y in one term | `emd_time` (per pixel, ms) and `emd_space` (x, y of the whole gap's counts, px) | Space is scored in px on the 2D map, without time |
| `loss.photo` | Interp stage only | Every training step with hidden frames, on the note path | Ties the path to the real in-between frames |
| Crops | Retried until ≥ `data.min_events` | 1 in 4 is plain random, quiet ones too | v8.3 rarely saw quiet crops and over-fired on quiet scenes |
| Removed | `jepa`, `sigreg` (LeJEPA), `mask` (masked slices), the student stage | – | The KL takes their place; `lejepa` is no longer needed |
| Defaults | `z_dim` 64, `pred_dim` 512, `flow_scale` 64 | 128, 384, 32 (the v8.3 runs' values) | A v8.3 student loads as is |

- **Starting from v8.3.** `train.init` takes a v8.3 student checkpoint: the event encoder drops its 6 frame input channels, and the gate's weights for the note start as a fresh layer's. The note heads start with mean 0 and spread 0.14 on both sides (no KL), so step 0 is close to the v8.3 student. The new parts (note heads, pixel branch) start fresh. Tiny or zero note weights, or a note that starts as pure noise (spread 1), leave the note unused: the decoder neither gains from it nor suffers its noise, so nothing pushes it.
- **KL.** `loss.kl` 1.0 (per pixel, like `nll`: together the ELBO). `loss.kl_free` 0.1 nats per note number (batch mean) cost nothing, and the KL weight rises from 0 over `loss.kl_warmup` 5000 steps, so the note is not shut off early. Watch `kl_number` (nats per note number) and `nll_no_note − nll` (what the note adds); if the note stays unused, lower `loss.kl`; if the guess path is far behind (`gap`), raise it or lower `model.note_dim`.
- **Generation** draws one note per gap (`sensor.seed`); `eval_interp.py` and `check.py` also draw (seed 0).
- **Cost.** Two decoder passes per step (note path and guess path) instead of one per stage, plus the image side every step.

```bash
torchrun --nproc_per_node 4 train.py train.init=runs/student_v8.3/last.pt train.out=runs/v9
```

Checks (CPU, toy; a v8.3 teacher 300 + student 150 steps as the start):
- **Warm start.** Loaded from the v8.3 student, step 0 gives its likelihood within 1.4% (1.329 vs 1.312; decoder outputs within 3–9%, from the note's starting noise). Only the new parts are missing from the checkpoint.
- **The note is used.** With the gate's note weights starting at 1e-3 (or the note at spread 1), the note stayed unused even at `loss.kl` 0.01 (0.02–0.17 nats per number). With the fresh-layer start and spread 0.14: at `loss.kl` 0.01, 1.4–1.6 nats per number and `nll` 0.849 < `nll_no_note` 0.854 (skip 3); at `loss.kl` 1, 0.09–0.16 nats per number. Toy motion is easy to predict from the frames, so little is left for the note there.
- **Same start, 500 more steps each:** v8.3 in its student stage (decoder frozen) vs v9 (one stage, `loss.kl` 1). Frames-only likelihood: v8.3 student 1.023 / 0.467 (skip 3 / 0), v9 guess path 0.857 / 0.392. Eval notebook, 3 val sequences × 10 frame pairs (toy edges are clouds for every model, so this says little about sharp edges):

| | × GT | Chamfer | ON % (GT 45.6) | IEI | Fano | PMSE-2 | PMSE-4 | count |
|---|---|---|---|---|---|---|---|---|
| v8.3 student (+500) | 0.78 | **1.934** | 48.1 | 0.352 | 0.579 | 0.0131 | 0.0047 | 0.245 |
| v9 guess path (+500) | **1.13** | 2.012 | **44.0** | **0.156** | **0.555** | **0.0114** | **0.0030** | **0.128** |

- Interp changes only the note writer (`teacher`, `post`); probe, resume, from scratch, 2-process DDP (gloo), `generate.py` (with and without background), `eval_interp.py --student`, `check.py` run. Full-size frames (625×970): padded to 640×992, `F` 80×124, note 20×31, outputs cropped back.
- Sizes: image-side head 16.2M (pixel branch 4.7M), note writer 8.0M + 0.6M, guesser 0.6M, decoder 26.0M.

### `v8.3` (separate branch)

Built from `v8.2`, for scattered, broken edges. On real data most generated events were drawn per pixel at random (slope + background: 61–80 % of the teacher's events, 71–86 % of the student's), and independent random events can't form lines (v6-wiggle's finding). The likelihood also rewards spreading events where the model is unsure. The model is v8.2's: the sampler draws slope events differently, and two losses are added.

| Change | v8.2 | v8.3 | Why |
|---|---|---|---|
| Slope events (sampler) | Poisson per pixel, polarity by coin flip | Each pixel adds up its expected slope events per polarity and fires each time the sum passes a whole number (uniform start phase, kept between gaps). The background stays Poisson | As a real pixel: every pixel an edge passes fires, no holes. Same expected count |
| `loss.emd` | – | Earth mover's distance between the expected and the real events, per polarity, along t (per pixel, ms), x (per row and bin, px) and y (per column and bin, px): shapes only, per real event. Teacher and student | The likelihood pays to cover every place an event might be (a cloud); this pays for how far events are off, so a sharp line beats a cloud. Chamfer is a distance too |
| `loss.pmse` | – | PMSE of a sampled stream as its expected value, `(E[N] − G)² + Var[N]`, on 2×2×2 and 4×4×4 blocks (16 time slices × px): crossings and slope events ~0 variance, background Poisson. Relative to the real blocks' mean square. Teacher and student | Trains PMSE directly; random events cost their variance |

- The likelihood still scores slope events as Poisson with the same rate; only the sampler fires them on schedule.
- Validation also prints `emd`, `pmse` and the student's `emd_student`, `pmse_student`.
- `loss.emd` 0.02: its value is a distance per event (about 25 on toy crops), so the term stays near the size of `nll`.
- Train teacher and student from scratch (v8.2 checkpoints also load: same model). The extra cost of the two losses was not measured on GPU.

```bash
torchrun --nproc_per_node 4 train.py train.stage=teacher train.steps=40000 train.out=runs/teacher_v8.3
torchrun --nproc_per_node 4 train.py train.stage=student train.init=runs/teacher_v8.3/last.pt model.pred_dim=384 train.out=runs/student_v8.3
```

Checks:
- Sampler alone, on the real v8.2 student (first 40 pairs, 50 sequences): Chamfer 4.844 → 4.839, PMSE-2 0.0312 → 0.0294, PMSE-4 0.0121 → 0.0118, IEI 0.233 → 0.253; Fano and ON % unchanged.
- Sampler (CPU): with constant rates every pixel's slope events are within 1 of the expected count (64×64 px, 4 gaps); background count and ON share as expected; a ramp gives crossings only.
- `emd` on one real event in a 256 px row: sharp in place 6.1, 3 px off 8.8, spread ±5 px 8.6, half the mass 11.2, 10× the mass 6.1, nothing 67. Predicting fewer events never lowers it.
- Toy (CPU), trained from scratch with the same budgets (teacher 800, student 400 steps), 3 val sequences × 10 frame pairs:

| | Chamfer | ON % (GT 45.6) | IEI | Fano | PMSE-2 | PMSE-4 | count |
|---|---|---|---|---|---|---|---|
| v8.2 | 2.29 | 41.7 | 0.313 | 0.650 | 0.0132 | 0.0046 | 0.23 |
| v8.3 | **1.91** | **46.5** | **0.295** | **0.577** | 0.0133 | 0.0049 | **0.15** |

- Tested and left out: two κ maps (ON only on rises, OFF only on falls). Alone: ON 32 % (GT 46 %), PMSE-2 0.019. With the two losses: Chamfer 1.82, but PMSE-2 0.0148 and PMSE-4 0.0061.

### `v8.2` (separate branch)

Built from `v8` (conv student head; v8.1's attention head is not in here). Two training changes; the model is v8's.

| Change | v8 | v8.2 | Why |
|---|---|---|---|
| Gap length | One `skip` per dataset | `skip: [lo, hi]`: one skip per batch, drawn evenly from lo..hi (hqevfi 0–4, eds 0–2, bsergb 0). The context frames follow the batch's stride | Generation and the paper's evaluation run on every frame pair (1-frame gaps); v8 saw only 3–5-frame gaps on hqevfi and eds and made far too few events on short gaps. The student's gap-length input now means something instead of naming the dataset |
| Masked slices (`loss.mask`) | – | A second teacher pass on a quarter of each batch with 2–3 of 8 time slices of its events hidden (set to −1; log counts are ≥ 0, so hidden is not empty). The decoder's path from that code must still make the hidden slices' events: the x-t loss with the visible slices set to the real counts, so only the hidden ones count | v5.3's trick, through the decoder instead of a separate head: the code must describe the whole gap from part of the events, closer to what the student does from frames alone |

- Validation: a skip range gives two lines per dataset, `val hqevfi skip4` and `val hqevfi skip0`. `mask` is the masked-slice score (same hidden slices at every validation; lower is better).
- Cost: the masked pass adds about a quarter of a teacher step; validation of hqevfi and eds takes twice as long (two skips).
- The measured frame noise and thresholds now also see short gaps (`nll_zero` moves, see the checks). Watch `c` per dataset.
- Train the teacher from scratch. v8 checkpoints load; a single `skip` number works as before.

```bash
torchrun --nproc_per_node 4 train.py train.stage=teacher train.steps=40000 train.out=runs/teacher_v8.2
torchrun --nproc_per_node 4 train.py train.stage=student train.init=runs/teacher_v8.2/last.pt model.pred_dim=384 train.out=runs/student_v8.2
```

Checks (CPU, toy):
- Skip range: the batch's skip sets the hidden frames, `dt` and the context stride; one skip per batch, drawn evenly (2,000 batches: 458 / 500 / 502 / 540 for skips 0–3).
- Hidden slices leak nothing: more events in a hidden slice change the masked code by 0.0, in a visible slice by 1.1. With no slice hidden the masked loss is 0 (1.6e-12). The masked loss reaches the teacher, the decoder and the thresholds; every stage and `model.tube` option gets gradients.
- Toy teachers, 800 steps each, toy gaps of 4 frames (skip 3) and of 1 frame (skip 0); events: expected per sampled draw against the real ones:

| Teacher | `nll` skip 3 | events skip 3 (real 56.1k) | `nll` skip 0 | events skip 0 (real 12.3k) |
|---|---|---|---|---|
| v8 (skip 3) | **0.452** | 56.5k | 0.432 | 4.5k (× 0.37) |
| skip 0–3 only | 0.478 | 58.3k | **0.382** | **7.4k (× 0.60)** |
| mask only (skip 3) | 0.483 | 56.2k | 0.407 | 5.4k (× 0.44) |
| v8.2 (both) | 0.567 | 59.9k | 0.387 | 7.0k (× 0.57) |

- Toy students (400 steps) on the last two teachers, skip 0–3: `nll_student` 0.944 / 0.485 (skip 3 / 0) on the skip-only teacher, **0.923 / 0.472** on the v8.2 teacher (gap 0.44 → 0.33 and 0.07 → 0.05). The masked teacher is worse on its own at skip 3, but its code is easier for the student, and the student is what generates.
- Random skip is what fixes short gaps (× 0.37 → × 0.60 of the real events); they are still short of the real count on toy. On real data compare against `loss.mask=0`.
- `generate.py`, `eval_interp.py`, `check.py` run.

### `v8` (separate branch)

Built from `v7`. Three parts removed and the student's head replaced; everything else is v7.

| Part | v7 | v8 | Why |
|---|---|---|---|
| RAFT | Frozen flows f01, f10: base motion (SloMo formula) and UNet input (with warp errors) | Gone. The decoder's flows are the whole motion: `F0 = a₁τ + a₂τ²`, `F1 = b₁(1−τ) + b₂(1−τ)²`, each term within ±`model.flow_scale` (64 px) | One fewer pretrained part; the teacher sees the motion in the events |
| UNet input | 12 channels: I0, I1, flows, warp errors | 6 channels: I0, I1 | No flows to give |
| `dL/dτ` | Exact slope from `render` (warp gradients) | Gone: `render` gives `L` and `Y`; slopes come from the grid | Training never used it; only the sampler did |
| Sampler | Quadratic pieces without a tube, linear pieces on the grid with it | Always linear pieces on a grid of at least 128 steps (finer where the path is fast) | One code path |
| Refractory time `R` | Learned per dataset (it kept rising to 0.2–0.4 ms) | Gone: after a crossing the pixel takes `ref = L` at once | ISI medians are 3–5 ms; the blind time touched few events and added a lot of code |
| Student head | Transformer: queries with an absolute position code, global attention over all context tokens | Conv head: the context time slots stacked on channels, `model.pred_depth` ConvNeXt blocks on the token grid, then 2 × 2 cells per token; no position code, no attention | Full frames failed: the position code took values never seen on 256 crops and attention spread over ~10× more tokens. A conv does the same at every spot, so any image size works |

What to expect:
- `z = 0` is now a cross-fade of the two frames with no motion, so `nll_zero` is much higher than in v7. Compare `nll` and `nll_student`, not `nll_zero`.
- Watch BS-ERGB (largest motions): the flows must now come from the decoder alone. Compare its `nll` with v7's teacher.
- v7 checkpoints don't load whole (the UNet's first layer changed and the refractory parameter is gone): train from scratch.
- The student runs on any image size: train on crops, run on full frames. `model.pred_depth` is now the number of conv blocks (8: 11.8M parameters at `pred_dim` 384, 20.2M at 512, without the backbone).
- `check.py`'s time-shift test uses the path at `z = 0`, which has no motion in v8, so it says little; use `check_align.py` for alignment.

Checks (CPU, toy):
- **Sampler = likelihood**, on a moving texture: 2,389 residual + background events sampled per draw against 2,400 expected; the nll is lowest at the true threshold (× 0.8 / 1 / 1.25), `κ` and `ν` (× 0.5 / 1 / 2).
- **Gradients** reach the teacher, decoder, student, `κ` and `ν` rows in every stage and with every `model.tube` option; the interp stage changes only the teacher.
- **Toy training** (800 teacher, 400 student, 300 interp steps, same settings as v7's toy run): teacher `nll` 0.48 (v7: 0.42), `nll_student` 1.00 (v7: 1.00), interp `photo` 0.0189 → 0.0160. On the training-style samples the student samples 47.5k events against v7's 48.8k (real 56k). `generate.py`, `check.py`, `eval_interp.py` run.
- **Student head**: shifting the frames by 16 px shifts the code by exactly 2 cells (max difference 0), so no absolute position is left. Toy student, same settings and about the same size (132k vs 142k parameters): gap `nll_student − nll` 0.43 for the conv head vs 0.52 for the transformer on training-size crops, 0.35 vs 0.47 on full toy frames. Both backbones (with LoRA) run at crop and larger sizes; gradients reach only the head and LoRA.
- On gaps of one frame, shorter than the toy training gaps (4 frames), both versions make too few events (v8 4.2k, v7 10.4k, real 12.3k); the crossings are the same, the learned residual rate differs. Train with `skip` close to the gaps you will generate.

```bash
torchrun --nproc_per_node 4 train.py train.stage=teacher train.steps=40000 train.out=runs/teacher_v8
torchrun --nproc_per_node 4 train.py train.stage=student train.init=runs/teacher_v8/last.pt train.out=runs/student_v8
```

### `v7` (separate branch)

Built from `v5.2`, trained from scratch. The aim: fewer hand-made parts, more capacity. The decoder switch-off test on v5.2 (all datasets) showed which hand-made parts carry weight.

| Change | v5.2 | v7 | Why |
|---|---|---|---|
| Tube width (`model.tube`) | Measured × a learned factor map (e^−3 to e^1) | Measured only (`measured`); `scalar` = × one learned factor per dataset; `false` = no tube | The factor map sat at both limits (p5 0.05, max 2.72; median 0.07 on HQ-EVFI): an on/off switch. The tube itself stays: tube off was the worst switch-off (chamfer +1.94, BS-ERGB +4.03) |
| Texture events | Rate `a·\|dL/dτ\|` of the **taut** path, a learned share `q` with the slope's polarity | **Residual events**: per pixel and polarity, `(κ_rise·rise + κ_fall·fall) / C_pol` of the **raw** path, plus a background `ν_pol` (6 decoder maps; they don't reset the pixel) | One learned rate replaces texture, `q`, the fixed `ν` and `nll_pol`. It reads the raw path, so a real change the tube flattens can still make events where `z` says so. On the taut path such a pixel would get no events at all |
| Background `ν` | Fixed 0.1 /px/s | Per pixel and polarity from the decoder; `model.nu` (0.1) at `z = 0` | Part of the residual rate |
| Arrival-time uncertainty `σ` (`sig_max`, `sig_patch`) | On | Removed | Switched off: nll +0.028, no change in generated events |
| Flow correction terms `K` | 3 | 2 | Without the 3rd term: nll +0.038 |
| Visibility | Cubic (tied to `K`) | Cubic (own constant `VIS` in `model.py`) | `V` constant in τ: nll +0.87 |
| Losses (teacher) | nll, nll_pol, xt, photo, smooth, sigreg | nll, xt, sigreg | `photo` moves to the interp stage; `smooth` and `cmax` dropped |
| Decoder (`model.depth`) | [4, 4, 8, 4], 15.3M | [4, 4, 12, 8], 26.0M | More capacity |
| Student predictor (`model.pred_dim`, `pred_depth`) | 384-d, 4 layers, 9.9M | 512-d, 8 layers, ~34M | More capacity |
| Interp stage (`train.stage=interp`) | – | Teacher only (decoder, sensor and student frozen), nll + photo; the noise table and thresholds are not updated | Frame interpolation as a separate fine-tune at the end |

Removed from the code (still on their branches): detail image, wiggle, painter, pattern loss, texture, `q`, `σ`, `nll_pol`, `smooth`, `cmax`. Checkpoints from older versions do not load whole (the decoder outputs changed).

The interp stage needs hidden frames. BS-ERGB is trained with `skip: 0`, so give it one hidden frame there (`data.sets.bsergb.skip=1`), or leave it out.

Checks (CPU, toy):
- **Sampler = likelihood.** 64×64 px with a big rise, a big fall, a small change below the tube, and frame noise. Over 20 draws the sampler makes 1,308 residual + background events per draw; the likelihood expects 1,314. The nll over `κ` × (0.5, 1, 2) and `ν` × (0.5, 1, 2) is lowest at the true values. Without the tube: 1,291 vs 1,314.
- **Raw slope.** On the small-change strip the taut path moves 0.006 (raw path 0.029): no crossings there, but residual events still come. Where the taut path is flat (78% of the pixels of a toy batch), the residual rate's gradient still reaches the raw path at every pixel.
- **Gradients.** In every stage and with every `model.tube` option, the `κ` and `ν` decoder rows get gradient. The interp stage changes only the teacher: decoder, sensor, student, noise table and thresholds stay bit for bit.
- **Toy training** (800 teacher, 400 student, 300 interp steps): validation `nll` 0.42 < `nll_student` 1.00 < `nll_shuffled` 1.06 < `nll_zero` 2.01; `res_share` 0.59. Interp: `photo` 0.0176 → 0.0156, `nll` 0.42 → 0.40. `generate.py` (learned and clean sensor), `check.py`, `eval_interp.py --student` run.

```bash
# 1. teacher + decoder
torchrun --nproc_per_node 4 train.py train.stage=teacher train.steps=80000 train.out=runs/teacher_v7
# 2. student (teacher and decoder frozen)
torchrun --nproc_per_node 4 train.py train.stage=student train.init=runs/teacher_v7/last.pt train.out=runs/student_v7
# 3. interp: teacher only, nll + photo (small lr)
torchrun --nproc_per_node 4 train.py train.stage=interp train.init=runs/student_v7/last.pt data.sets.bsergb.skip=1 \
    train.lr=5e-5 train.warmup=500 train.steps=20000 train.out=runs/interp_v7
python eval_interp.py --ckpt runs/interp_v7/last.pt --split test --n 200

# optional: LoRA fine-tune of the video backbone (V-JEPA 2.1 or LeVJEPA), from the trained student (head first, then LoRA)
torchrun --nproc_per_node 4 train.py train.stage=student train.init=runs/student_v7/last.pt model.lora_rank=16 model.lora_blocks=8 \
    train.lr=2e-5 train.lora_lr=5 train.warmup=500 train.steps=15000 train.out=runs/student_v7_lora

# tube ablation (teacher stage, everything else the same)
torchrun --nproc_per_node 4 train.py train.stage=teacher model.tube=scalar train.steps=80000 train.out=runs/teacher_v7_scalar
torchrun --nproc_per_node 4 train.py train.stage=teacher model.tube=false  train.steps=80000 train.out=runs/teacher_v7_notube
```

#### LoRA on the video backbone (optional)

`model.lora_rank > 0` adds LoRA (`W x + B A x`) to the attention (`qkv`, `proj`) of the last `model.lora_blocks` blocks of the video backbone (`vjepa2_1` or `levjepa`); everything else in the backbone stays frozen. It trains in the student (and joint) stage with its own learning rate (`train.lr × train.lora_lr`, no weight decay), and its weights are saved in the checkpoint (the frozen backbone is not).

- Start it from a trained student (`train.init`): `B` starts at 0, so step 0 predicts exactly what the frozen student predicts. Training a new head and LoRA together lets the head's early noise pull the backbone features around.
- Gradients reach only the LoRA blocks: nothing is stored for the frozen blocks before them, so memory grows with `lora_blocks`, not with the backbone's 24 blocks.
- Decide by `gap` on validation per dataset against the frozen student: smaller gap = the frozen features were the limit; a smaller train gap with a larger val gap = overfitting (lower `lora_rank` or `lora_blocks`).
- Checked here (official V-JEPA 2.1 code and LeVJEPA's v1 ViT from its GitHub repo, random weights): with `B = 0` the output equals the frozen backbone exactly; only the LoRA weights get gradients and only the LoRA blocks build a graph; teacher and decoder stay bit for bit; resume, `generate.py` and `eval_interp.py` run from a LoRA checkpoint.

### `v5.2` (separate branch)

v5.1's validation numbers flattened out (`nll_pol` ≈ 0.48 at every check, `q` stuck near 0.6–0.67): the path cannot put an edge at the right time at each pixel, so events fall back on texture. Two limits sit before the losses: one path code per 16×16 px, and the teacher sees events in 16 time bins (~2.3 ms each) while the losses check timing at ±1 ms. Trained from scratch:

| Change | v5.1 | v5.2 |
|---|---|---|
| Path code cell (`model.patch`) | 16 px | 8 px: one code per 8×8 px; the teacher has one level less, the student predicts on the 8×8 grid (2×2 queries per V-JEPA token); the decoder already resizes z |
| Teacher time bins (`data.bins`) | 16 | 32 (~1.1 ms each) |
| Teacher blocks per level (`model.enc_depth`) | 1 | 6 (teacher 8.0M parameters with the v5 width; trainable total ~33M) |
| `loss.photo` | 1 | 10: at 1 its value (~0.05) barely pulled the path toward the real frames |
| `loss.xt` | 1 | 2 |

Datasets trained with `skip: 0` (BS-ERGB) have no hidden frames, so no `photo` loss; see 4. Data.

Checks (CPU, toy): with `patch: 16`, `enc_depth: 1` the teacher and student losses and all gradients equal v5.1, bit for bit (and old v5 / v6 configs as before); at patch 8: teacher, student, `generate.py`, `eval_interp.py`.

```bash
torchrun --nproc_per_node 4 train.py train.stage=teacher train.steps=80000 train.out=runs/teacher_v52
```

### `v5.1` (separate branch)

v5 fine-tuned, to fix its main problem: **ON and OFF mixed on each curve** in x-t / y-t. The cause is in v5's loss. v5's texture events take a coin-flip polarity at a rate `a·|dL/dτ|` that is highest on the curves, so the likelihood can explain any wrong-polarity event on a curve as cheap texture, and no other loss checks polarity. Three changes to the likelihood, plus the x-t / y-t loss (which v5 never had):

| Change | What it does |
|---|---|
| **Texture follows the slope's polarity** (`model.texture_pol`) | A share `q` of the texture events takes the polarity of the path's slope, `1 − q` the other one: per unit τ, ON `a·(q·rise + (1−q)·fall)/C_on`, OFF `a·(q·fall + (1−q)·rise)/C_off`. `q` is learned per dataset (`log_q_odds`, own learning rate `train.q_lr` × `train.lr`) and starts at 0.5, which is exactly v5. GT has 9–21% opposite-polarity events near curves, so `q` should settle near 0.8–0.9. Likelihood, its cost term, the x-t loss and the sampler all use it |
| **Polarity part again** (`loss.nll_pol` 1.0, `losses.polarity_loss`) | Every event's score splits into "an event here, now" and "this polarity". This weighs the second part again: per real event, of the events the model expects at that pixel within ±`loss.pol_win` ms (1 ms; crossings, texture with its share, background), the share with the event's polarity; −log of it, averaged. It asks only which polarity |
| **Timing shift shared per patch** (`loss.sig_patch` 8) | The likelihood's timing uncertainty (a shift `d ~ N(0, sig²)` it averages over) is shared by each 8×8 block of pixels, not drawn per pixel. Wrong motion moves a whole region's events together; scattering single pixels in time now costs more |
| **x-t / y-t loss on** (`loss.xt` 1.0) | ON and OFF maps on blurred x-t / y-t slices, texture counted with its polarity share |

`config.yaml` holds v5's sizes (`model.depth [4, 4, 8, 4]`, `model.z_dim 64`, `data.min_events 1500`), so a v5 checkpoint loads whole.

Checks (CPU, toy: a soft edge moving 20 px per gap over a slowly varying background, v5 texture):
- **Old configs** (v5, tube only, v6 wiggle): same losses, gradients and sampled events as before, bit for bit.
- **`q = 0.5` is v5:** same nll, same expected texture, same events (10,773 = 10,773).
- **Sampler = likelihood:** 5,657–5,676 texture events where 5,601 are expected; share of texture events on the edge with its polarity 0.51 at `q = 0.5`, 0.86 at `q = 0.85`.
- **The likelihood finds `q`:** on events made with `q = 0.85`, the nll over `q ∈ {0.5, 0.7, 0.8, 0.85, 0.9, 0.97}` is lowest at 0.85.
- **Polarity term:** 0.27 on the model's own events, 0.37 with `q = 0.5`, 2.39 with every polarity flipped (coin flip: 0.69); its gradient reaches the path, the texture and `q`.
- **Shared timing shift:** moving a whole curve 0.6 ms late costs +0.10 (per pixel: +0.19); moving each pixel 0.6 ms early or late at random costs +0.36 (per pixel: +0.20).
- **From a v5-config checkpoint:** loads whole, `q` starts at 0.5; teacher (with resume), student, `generate.py`, the v5.1 notebook.

Train (empty `train.out`):

```bash
torchrun --nproc_per_node 4 train.py train.stage=teacher train.init=runs/teacher_v5/last.pt train.lr=1e-4 train.steps=60000 train.out=runs/teacher_v51
```

The validation line adds `xt`, `nll_pol` (lower = polarity closer to GT) and `q`. The nll is not comparable with v5's: the shared timing shift scores differently.

### `v6-wiggle` (separate branch)

Built on `v5-texture`, fine-tuned from a v5 checkpoint. Trained longer, v5 gets the number and place of events close to GT (0.8–1.35× GT events, against 0.15–0.77× for v4; lower nll on every checked sample), but:
- **ON and OFF are mixed on each curve** in x-t / y-t. v5's texture events take a coin-flip polarity, and their rate `a·|dL/dτ|` is highest exactly on the curves, so an OFF curve gets about as many texture ON events as OFF.
- **The dots form a cloud around the curves, not streaks**: every pixel draws its texture events alone.

Real texture is brightness, not events: small wiggles riding on the path. On a steep curve a wiggle only moves the curve's events in time (to make an event of the other polarity it would have to rise a full threshold against the fall); where the path is flat and the surface moves, it makes up-and-down events: a bright blob gives ON on its front and OFF on its back.

| Change | What it does |
|---|---|
| **Wiggle** (`model.wiggle`, replaces `model.texture`) | One decoder output per pixel: the wiggle size `A` (log brightness, 0.01 at `z = 0`, up to 1.5). **On curves:** the thresholds get the wider spread `1/k_A = 1/k + 2A² / c̄²` (`c̄ = (C_on + C_off)/2`, `model.wiggle_k`): the curve's events scatter in time, with the curve's polarity. **Pairs:** per unit τ and per polarity, `A · speed · exp(−|dL/dτ| / (A · speed)) / (C_on + C_off)` (`model.wiggle_rate`), with `speed = |dF0/dτ|` the speed (px per gap) of the image point the pixel sees: a wiggle of `A` per pixel of motion, and none where the path's own change outruns the wiggle. Pair events don't reset the pixel; the likelihood sums over which events were crossings with v5's forward pass (`loss.mix`). The slope and speed in the rate carry no gradient: the wiggle size is learned, the path and flow are not bent to make texture |
| **Random texture moved by the flow** (`physics.Simulator`; with `model.painter` this is the painter's starting point, below) | A smooth random brightness pattern on the frame-0 plane (white noise blurred over `sensor.grain` = 2 px, also outside frame 0), scaled per pixel so one pixel of motion changes it by `A` on average, seen by each pixel at `p + F0(τ)`. A pixel fires each time the pattern crosses a rung of a ladder with rungs `(C_on + C_off)/2` apart, at its own random height: ON going up, OFF going down, kept with probability `exp(−|dL/dτ| / (A · speed))`. The expected count is the likelihood's. Nearby pixels see the same blob, so texture events form soft patches along the motion with one polarity on each blob edge. A new texture every gap. (The first v6 sampler drew single-pixel specks instead: thin straight lines in x-y, regular dotted columns in x-t / y-t, and OFF and ON one pixel apart; replaced, same checkpoint) |
| **x-t / y-t loss counts texture** (`loss.xt` 1.0) | The texture events the model expects (pairs, or v5's texture) are added to the expected ON / OFF counts, so a 50/50 texture inside a one-polarity curve costs directly |
| From `v6-detail` (kept, off) | The x-t / y-t loss, decoder outputs matched by name on `train.init`, the detail image (`model.detail: false`) |

**Learned texture (latest).** Every texture rule above was hand-made, and the losses can't shape it: the nll scores each pixel alone, and gradients can't go through drawn events. So the texture's look is now learned:

| Change | What it does |
|---|---|
| **Texture painter** (`model.painter`, `model.Painter`) | A small conv net (4 dilated layers, reach 15 px, ~30k parameters): noise + frame features → the wiggle's texture on the frame-0 plane. It starts as the hand-made texture above (blurred noise times a learned scale; its last layer starts at 0). The texture is scaled so one pixel of motion along the flow changes it by 1 on average over ~16 px around, so the count of texture events stays the likelihood's and the painter only sets the look. It needs no events: teacher and student draw texture the same way. Own learning rate (`train.painter_lr` × `train.lr`): it starts from scratch even in a fine-tune |
| **Pattern loss** (`loss.stats` 1.0, `losses.stats_loss`) | Model events (the path's, plus one texture drawn by the painter) against real events, compared by statistics of x-y-t blocks (16 of the gap's 64 time bins × 32 × 32 px, 8 random blocks per sample) at the same place, not pixel by pixel. A block holds every x-t and y-t slice through it. Default `stats_kind: features`: the mean rectified response of 64 fixed random 3D filters (5×5×5 over ON/OFF, two scales), i.e. which small x-y-t patterns occur and how often (an OFF line with an ON line one pixel behind it, a slanted streak, a lone dot); `spectrum`: band powers of ON + OFF and ON − OFF. Squared difference of log. Both sides are draws of events: the path's with fixed thresholds from a random start, the texture's as the sampler makes them; the gradient comes through the texture's expected count (straight-through). Trains the painter and the wiggle size, not the path |
| **Path alone** (`sensor.texture_events: false`, notebook `TEXTURE = False`) | Generation without texture events (v5's or the wiggle's), to see the curves alone |

Checks for the learned texture (CPU, toy):
- **Old configs** (v5 texture, tube only): same losses, gradients and sampled events as before, bit for bit. Wiggle without painter: same losses and gradients; its sampler now scales the texture locally along the flow (counts 0.97× the likelihood's, painter or not).
- **Gradients:** the pattern loss reaches the painter and the wiggle row of the decoder; the path's rows get exactly 0.
- **Learning a hidden texture from events only:** flat frames, a hidden texture of thin slanted dark lines moving 15 px per gap. The true texture drawn again scores best on both statistics (the loss is calibrated; a first version compared the expected count plus a Poisson floor and was not: real sensor events are far more regular than Poisson). After 750 CPU steps with random filters: texture events in an OFF-ON pair 0.28 (truth 0.27, start 0.10); filter distance 0.072 → 0.053 (truth 0.040); spectrum distance 0.608 → 0.565 (truth 0.442). Spectrum only (2000 steps) gets its own distance to 0.53 but overshoots the pairs (0.38) and gets worse on the filters (0.075), so random filters are the default. Not there yet on this small test: the lines' direction shows in y-t, x-t is still scattered. Real training sees far more data.
- **From a v5-config checkpoint:** texture row dropped, wiggle row 0, painter new; teacher training with the pattern loss, resume, `generate.py`, and the v6 notebook (texture on and off).

Checks (CPU, simulated events; a soft edge moving 20 px per gap over a slowly varying background):
- **Old configs** (v5 texture, v4-like): same losses, gradients and sampled events as `v5-texture`, bit for bit.
- **Counts:** the sampler makes 33,081 ± 1,291 texture events (5 seeds) where the likelihood expects 33,023. With diagonal motion and a curved edge: 0.96–1.00× the expected count for `A` from 0.01 to 0.5 and grain 1–3 px (the speck sampler: 1.26×).
- **Likelihood vs sampler:** on events sampled with wiggle `A`, the likelihood over `A × (0.25, 0.5, 0.7, 1, 1.4, 2, 4)` is lowest at ×1.
- **Polarity on a curve:** on an OFF curve, 94% of the events near it are OFF with the wiggle, 74% with v5's texture.
- **Texture look:** 75% of the texture events have a same-polarity texture event one pixel further along the motion, one pixel of motion later (v5's texture: 34%). Texture events in an OFF-ON pair at the same pixel within 1.5 px of motion: 10% (specks: all). Neighbours across the motion firing at the same time agree in polarity 97% of the time (specks: 52%).
- **x-t / y-t loss:** its gradient reaches the wiggle size.
- **Init from a v5-config checkpoint:** path rows kept, texture row dropped, wiggle row 0. Teacher, student, `generate.py`, `check.py` on toy data.

Train: fine-tune from the v5 checkpoint (empty `train.out`; add your v5 run's size settings, e.g. `model.depth`, `model.z_dim`, if they differ from `config.yaml`). The optimizer and schedule start fresh, so use fewer steps and a lower lr than a run from scratch:

```bash
torchrun --nproc_per_node 4 train.py train.stage=teacher train.init=runs/teacher_v5/last.pt train.lr=1e-4 train.steps=60000 train.out=runs/teacher_v6p
```

The wiggle starts at 0.01 everywhere (v5's texture output means something else), so the event count first drops toward v4's and comes back as the wiggle grows. The validation line adds `wiggle` (mean size), `xt` and `stats` (pattern loss; lower = texture closer to real).

### `v6-detail` (detail image, separate branch)

Built on `v5-texture` (below). What the v4 / v5 checks showed, per dataset (HQ-EVFI / BS-ERGB / EDS):
- v4 makes 0.50× / 0.17× / 0.55× of GT's events. Most missing events are up-and-down pairs (HQ 98%), most likely small things passing that the frames don't show.
- v5's texture events have coin-flip polarity (50% polarity agreement, GT 79 / 84 / 91%) and break the one-polarity bursts (HQ 55 → 41%, EDS 57 → 38%): independent random events can't form curves.
- Blurred x-t / y-t agreement with GT (4 px, 4 ms): 0.83 / 0.69 / 0.82 for v4, against 0.97–1.00 for two samples of the same path. The tube is not the cause (without it: 0.83 / 0.64 / 0.79).

| Change | What it does |
|---|---|
| **Detail image** (`model.detail`) | A log-brightness image added to both keyframes before `render` moves them. Its mean per frame (`±2`, e.g. sharper edges) comes from the decoder like the rest of the path. Its random part `σ·n` lives at frame 0 and is moved to frame 1 by the path's own flow `F0(1)`, so a small dark thing makes OFF then ON at every pixel it crosses: connected curves in x-t / y-t, one polarity each. `σ` is a decoder output (0.01 at `z = 0`); `n` has the prior `N(0, 1)` per pixel. **Teacher:** a full-resolution branch (`detail_enc`, a small UNet on the event voxel + frames + flows) gives the posterior `N(m, s²)` of `n`; training uses a sample, validation the mean. **Generation / student:** `n ~ N(0, 1)`. The sampler, tube, likelihood and threshold fit are unchanged |
| **Detail price** (`loss.detail_kl`) | `KL(posterior ‖ prior)` per pixel, added to the likelihood (1 = the proper value, an ELBO). The teacher puts a detail only where the events pay for it, so the detail can't cheaply soak up path errors (what learned `k`, `ν` and v5's texture rate did). The KL also pins `σ` to the size of the details the teacher finds, which is what generation draws |
| **x-t / y-t loss** (`loss.xt`) | The ON / OFF events the path is expected to make (rise / `C_on`, fall / `C_off`, plus background) against the real events, both cut into x-t slices (one per row) and y-t slices (one per column), blurred by `loss.xt_blur` (2 px, 2 ms), compared slice by slice with the generalized KL of counts. It compares curves, not single events (which pixel fires when inside a curve is the sensor's randomness). Targets too few events along a curve, and curves a few ms or px off. 64 time bins (`losses.XT_BINS`) |
| **Texture off** (`model.texture: false`) | v5's random events are left out (the code stays) |
| **Init by name** (`train.py`) | Decoder outputs of the init checkpoint are matched by name (`model.head_rows`): from v4 or v5 the path outputs are kept, the texture row is dropped, the detail rows start at 0 |

Checks (CPU, toy data and simulated events):
- **Old configs** (no detail, `loss.xt` 0; v5 and v4-like): same losses and gradients as `v5-texture`, bit for bit, teacher and student stage.
- **Detail image off = no detail:** with `n = 0` and its outputs at 0, the path equals the path without it (difference 0); the random part at frame 1 is the frame-0 one moved by the path's flow.
- **Reads what the frames don't show:** flat gray frames, dark 2×2 specks present only in the events, moving 8 px per gap. On one batch, after 300 steps the teacher's detail correlates 0.98 with the true specks; `nll` −3.34 nats per pixel against 6.40 without the random part, for a KL of 1.07.
- **x-t / y-t loss:** 6e-6 (the background floor) when expected and real counts match; gradients agree with finite differences (median relative error 1e-7); an edge off by ±1 / 2 / 4 / 8 ms costs 0.15 / 0.58 / 2.3 / 8.5, against 0.01 when aligned.
- **Init from a v5-config checkpoint:** path rows kept, texture row dropped, detail rows 0.
- **Smoke:** teacher, student, `generate.py`, `check.py` on toy data.

Cost: the detail branch (UNet at full resolution, 32 / 64 / 128 channels); the x-t / y-t loss keeps two `2 × 64 × H × W` volumes per sample (recomputed in backward, a few GB at peak for batch 8 and 256² crops).

Train each run from scratch (`train.out` empty), one change at a time (on the `v6-detail` branch, whose config has `detail: true`, `xt: 0.1`):

```bash
torchrun --nproc_per_node 4 train.py train.stage=teacher model.detail=false loss.xt=0 train.out=runs/teacher_v6_base
torchrun --nproc_per_node 4 train.py train.stage=teacher model.detail=false train.out=runs/teacher_v6_xt
torchrun --nproc_per_node 4 train.py train.stage=teacher train.out=runs/teacher_v6
```

Before training, run `check_data.py` on BS-ERGB (time offset and pixel shift): a misaligned frame teaches the detail image the wrong edges.

### v5 (`v5-texture`)

Built on `v4-tube` (below). In v4 the background was clean, but dense moving regions had about half of the real events. On dense pixels v4 had the right net change (ON − OFF) and missed **up-and-down pairs**: HQ-EVFI 98%, BS-ERGB 79% and EDS 60% of the missing events. Those come from fine texture the frames don't show. The learned threshold was also off by 12–43% against the data, because it was soaking up path errors.

| Change | What it does |
|---|---|
| **Texture rate** (`model.texture`) | One more decoder output `a ≥ 0` per pixel (×1 = 0.01 at `z = 0`): hidden up-and-down change per unit of path change. It adds random events at `ρ_pol = a·|dL/dτ| / (2·C_pol)`, ON and OFF. They come only while the path moves (0 on a static background) and cancel in pairs, so the net change stays the path's job |
| **Pairs don't reset the pixel** | An up-and-back swing leaves the pixel's reference where it was, so texture and background events don't reset it; only real crossings do, and a pixel's events add up to its brightness change. The likelihood doesn't know which events were crossings: a forward pass over each pixel's events sums over it, looking back up to `loss.mix` events (16) for the last real crossing, or none since the gap started. Each pixel pays for the texture events it expects, `a · TV(path) · (1/C_on + 1/C_off)/2` |
| **Measured thresholds** (`model.measure_c`) | Over a gap a pixel's events add up to its change, `E[c_on·N_on − c_off·N_off | d] = d`, `d = L1 − L0`, whatever the path did (pairs cancel). The counts are the noisy side, so `(c_on, c_off)` is fitted as counts on change, with the rising and the falling part of `d` as the two equations. Pixels with `0.5 ≤ |d| ≤ 2` only. Kept as running sums per dataset (saved in the checkpoint); `log_c`, `log_r` are not trained |
| **`loss.smooth` 0.05** (was 0.01) | Also covers the tube factor and `log a`. Neighbors get the same path over the whole gap, so an edge reaches them at consistent times (continuous x-t / y-t), and texture forms solid areas |
| **Sampler warm start** (`Simulator.warm`) | Run the gap before and drop its events, so the pixels start the gap in a real state instead of the stationary guess (no burst in the first slice). The sampler's output also has `s` per event: 0 crossing, 1 background, 2 texture |

Checks (CPU, toy data and simulated events):
- **Forward pass:** equal to a brute-force sum over all 2^n crossing/other labelings of a pixel's events (to 1e-6 with a window of 16 for 7 events, and of 8 for 12 events).
- **Texture rate:** on events simulated with a known `a` (0.5, 1.0), the likelihood is lowest at the true `a`.
- **Events add up:** the simulated events add up to exactly 1.00× the frame change for any `a`. Pairs that reset the pixel would give 0.85× at `a` 0.5 and 0.74× at `a` 1.
- **Thresholds:** recovered from simulated events (0.250 / 0.354 vs 0.25 / 0.35, 60 samples). On the toy data, which has a real camera's dead zone (after rising, a pixel must fall a full threshold before an OFF event), the fit is about 10% high: a pixel that reverses direction loses up to one event.
- **Old configs** (no texture, no measured c): same loss and events as v4. Gradients agree to about 1e-8, because the backward pass adds terms in a different order.

Cost: the likelihood with texture took about 2× as long on CPU (toy batch). It grows with `loss.mix` and with the busiest pixel's event count.

### v4 (`v4-tube`)

Built on `v2-sensor-teacher` (not on `v3-vit-dpt`). Two changes, both for the salt-and-pepper noise in static regions, which was strongest at the end of the gap:

| Change | Why |
|---|---|
| **Timing warp pinned at the frames** (`losses.event_nll`) | The arrival-time uncertainty used to delay the whole path by `d`, so the last `d` of the path fell outside the window and was never scored. A change there was almost free (≤ 0.8 nats per pixel at `sig` 0.03), and the teacher learned to put its leftover brightness changes in the last few percent of the gap. Now events at `t` see `L(φ(t))` with `φ(t) = t − d·sin(πt)`: off by `d` mid-gap, exact at both frames, so every `d` scores the whole path. `d = 0` is the old loss |
| **Tube** (`model.tube`) | The path must end at frame 1, so frame noise between I0 and I1 had to be crossed somewhere and made events. The pixels now see the taut string in the tube `|g − L| ≤ ε`: the path with the fewest threshold crossings that stays within `ε` of `L`, with free ends. Changes smaller than the noise make no events, real edges stay |

The two go together: with the hole closed but no tube, the frame noise has to be paid for somewhere, and the threshold `c` would absorb it.

Tube width, no hand-set value:
- **Measured noise:** during training, at pixels with no event in the gap, `L1 − L0` is pure frame noise. A running table (like BatchNorm statistics, saved in the checkpoint) keeps `σ_L = median|L1 − L0| / 0.6745 / √2` per dataset and per brightness bin (16 bins of `log(Y + eps)`).
- **Width:** `ε = 1.96/√2 · σ_L`, so 95% of pixels that only see noise can stay flat (`L1 − L0 ~ N(0, 2σ²)` fits in `2ε`).
- **Learned factor:** the decoder gives one more output, a factor `exp(g)` on `ε` (×0.05 to ×2.7, ×1 at `z = 0`). The events narrow the tube where they show a real small change.
- **Taut path:** the mean of the forward and backward play-operator paths (a DVS pixel is itself a play operator). Each value is one value of `L ± ε`, so backward routes every gradient to that value and keeps only an int8 per step.

---

## 1. Parts

| Part | What it does |
|---|---|
| `v9.23`, frozen | Image side (V-JEPA 2.1 ViT-B + LoRA, conv head, pixel branch) → `F` on the 8 px code grid; guesser → one note per gap; gated decoder → flows (`K` time-polynomial terms per frame) and visibility; `render(s, u)` → `L`. Details: the `v9.23` branch |
| `model.frozen_gap`, `frozen_clips` | The frozen stack on a batch of gaps: renderer state, code `z` = [`F`, note draw], backward flows at u = 1/8 … 7/8; for clips also `L` on the training grid |
| `model.PassageDecoder` | Tokens from `L`, `z`, gap length; motion-guided cross-attention to I0, I1 → 2 passages per pixel (`model.passages`, `model.passage_r`) |
| `physics.Camera` | Fixed readout: exact crossings on merged knots, background, dead time; state per sequence |
| `losses.event_loss`, `quiet_loss` | The two training terms; `event_errors`, `event_times`, `conflicts` for validation |
| `coverage.py` | Pixel-gap tables, distance bands, count matching, scores, selection rule; `clip_readout` for the validation line |

## 2. Files

| File | Content |
|---|---|
| `model.py` | `v9.23` model (unchanged) + the `v10` passage decoder at the end |
| `physics.py` | Camera profile loader, base-path rendering (`render_path`), `Camera` readout |
| `losses.py` | Event and quiet terms |
| `data.py` | Sequence reader, `v9.23`'s `PairDataset` (for `eval_interp.py`), `v10`'s `ClipDataset`, batch sampler, config loader |
| `camera.py` | Camera profiles from the base checkpoint (+ quiet recordings) |
| `train.py` | Trains the passage decoder (single GPU or `torchrun` DDP, bf16, resume) |
| `generate.py` | RGB video → events `.npz`; without `--decoder` the raw path (run B) |
| `fit.py` | Run C: passages fitted straight to real events |
| `coverage.py` | Support scores and checkpoint selection |
| `check.py` | Numerical checks of the readout and the losses (no data) |
| `eval_interp.py` | `v9.23`'s frame interpolation scores (unchanged) |
| `HQ-EVFI/hqevfi.py`, `BS-ERGB/bsergb.py`, `EDS/eds.py`, `CED/ced.py` | One converter per dataset: the download (or its extracted folder) → the training layout |
| `check_data.py`, `check_align.py` | Checks of the converted data (no model needed) |
| `toy_data.py` | Synthetic dataset for smoke tests |
| `config.yaml` | All settings |

### Code used as-is from other projects

| Part | Source | How |
|---|---|---|
| V-JEPA 2.1 ViT-B | [facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2) | `torch.hub.load(..., "vjepa2_1_vit_base_384", pretrained=False)`, then the official checkpoint (`vjepa2_1_vitb_dist_vitG_384.pt`, `ema_encoder`). The repo's hub file points downloads to `localhost`, so the URL is set in `model.py` |

---

## 3. Install

```bash
pip install -r requirements.txt
```

---

## 4. Data

Four RGB + event datasets, trained together (`data.sets` in `config.yaml`). One script per dataset turns the download into the training layout.

| Dataset | Event camera | Frames | Test split | Download | Script |
|---|---|---|---|---|---|
| HQ-EVFI (TimeLens-XL, ECCV'24) | Prophesee EVK4-HD, beam splitter, pixel-aligned | RGB, 142 fps | official (TimeLens-XL `dataset_dict.py`) | [Google Drive zip](https://drive.google.com/file/d/104ZMJ-M_frImOOCGfLk_HDb2FV1trveT) | `HQ-EVFI/hqevfi.py` |
| BS-ERGB (Time Lens++, CVPR'22) | Prophesee Gen4M, beam splitter, aligned | RGB, 970x625, ~20-28 fps | official (train / val / test) | [timelens-pp](https://github.com/uzh-rpg/timelens-pp) | `BS-ERGB/bsergb.py` |
| EDS (CVPR'22) | Prophesee Gen3 640x480, beam splitter | RGB, 640x480, 75 Hz | sequences 02, 06, 10, 14 | ["Archive file" per sequence](https://rpg.ifi.uzh.ch/eds.html) | `EDS/eds.py` |
| CED (CVPRW'19) | Color DAVIS346: same pixels as the frames, RGBG Bayer | `image_raw` demosaiced (rggb), linear | every 5th sequence of each category | [zip per category of ROS bags](https://rpg.ifi.uzh.ch/CED.html) | `CED/ced.py` |

```bash
python HQ-EVFI/hqevfi.py --src HQ-EVFI/HQ-EVFI.zip --out data/hqevfi   # also fetches TimeLens-XL dataset_dict.py (or --lists)
python BS-ERGB/bsergb.py --src BS-ERGB/bs_ergb.zip --out data/bsergb
python EDS/eds.py --src EDS/*.tgz --out data/eds                       # --mid-exposure if check_data.py says so
python CED/ced.py --src CED/*.zip --out data/ced
```

- `--src` takes the downloaded archives, or the folders they were extracted to (frames are then hard-linked: no extra disk).
- Zips are read in place. EDS archives and the HQ-EVFI inner zips are unpacked one at a time to `<out>/.tmp` and removed.
- A finished sequence gets a `done` file: a second run skips it and redoes unfinished ones. `--dry` only lists sequences and splits.
- BS-ERGB: Time Lens++ Evaluation License (non-commercial internal evaluation, no derivatives).

Layout per sequence (`<out>/{train,val,test}/<sequence>/`, plus `<out>/info.json` with camera, frames, split and source):

```
seq/
  frames/000000.png ...   # RGB, aligned with the event pixels
  frame_ts.npy            # (N,) float64, seconds, 0 at the first frame
  ev_t.npy                # (M,) float64, seconds, same clock, sorted
  ev_x.npy  ev_y.npy      # (M,) int16
  ev_p.npy                # (M,) int8, +1 / -1
  bayer.txt               # CED only: color filter of the event pixels (top-left 2x2 in reading order)
  done                    # conversion finished
```

Check the data before training:

```bash
python check_data.py data/hqevfi data/bsergb data/eds data/ced   # --full reads every event (slow on 1e9-event sequences)
```

- Every sequence: frames, times, events (order, pixel range, polarity, events per frame interval, cover of the frames). Problems are marked `!`.
- Every dataset, without the model: time offset of the frames, pixel shift and gamma, from the net events vs the log change between neighbouring frames. The time offset uses pixels that change the same way over 3 frame intervals (a pixel that turns around delays its events). `check.py` does the same time check with a trained model.

Joint training, `data.sets` in `config.yaml`:

- Each entry: `root` (holds `train/` and `val/` or `test/`), `skip: [lo, hi]`, `weight`, `gamma`. Same datasets in the same
  order as the base (the position is the dataset id of the brightness mapping); CED stays as `null`.
- `skip`: frames hidden inside a gap. Every batch: one dataset (∝ `weight`) and one skip from its range (`v10`: 50–70 ms
  gaps 3× as often). Validation runs at both ends of each range.
- A clip counts if its span has events at its shortest stride (gaps without any event are holes in the recording).

---

## 5. Train

```bash
# 0. camera profiles, once, frozen before training (thresholds: estimates from v9.23; add quiet recordings where you have them)
python camera.py runs/v9.23/last.pt cameras hqevfi bsergb eds quiet=eds:data/eds_quiet/seq0

# 1. the passage decoder (v9.23 frozen); add torchrun --nproc_per_node 4 for multi-GPU
python train.py

# run E: after the one-line edit in MotionCross.forward (self.off(q) -> 0 * self.off(q))
python train.py train.out=runs/v10_e

# sensitivity to gaps above 70 ms
python train.py data.sets.bsergb.skip=[0,0] train.out=runs/v10_le70

# run C: direct passage fits on a few validation clips
python fit.py fit.clips=8 fit.iters=400
```

Every command accepts dotted overrides. The run resumes from `train.out/last.pt`. Checkpoints hold the decoder only.

### What to watch

| Value | Meaning | Healthy |
|---|---|---|
| `event`, `quiet` | The two terms (`0` suffix in validation: the same clips with `r = 0`) | Below their `0` values |
| `usable` | Share of scored events with a predecessor at their pixel | Stable; low for sparse crops |
| `A`, `tiny` | Mean passage amplitude; share of passages with coincident knots | `A` grows from ~0.02; `tiny` near 0 |
| `conflict` | Share of real same-pixel event pairs closer than the camera's `ρ` (the readout cannot make them) | Near 0; else check `ρ` |
| `event_burst`, `event_single` | Event term for events less / more than 1 ms after the pixel's previous one | Both fall |
| `recall` | Count-matched recall 3–11 px from gap-end activity (validation readout of the clips) | Above `recall0` |
| `precision`, `pair_f1`, `quiet_fp` | Active-pixel precision, ordered-pair F1, quiet-region false positives | Not below their `0` values |
| `count`, `native_recall` | Generated / real events; band recall before matching | `count` near 1 |
| `photo` | `U` at the hidden frames vs their log brightness (skip > 0) | Not above `photo0` |
| `disp`, `disp90`, `gap_ms` | `v9.23`'s displacement over the gap (px, mean and 90th percentile), gap length | — |

A line `no event terms in this batch (...)` names a batch whose term added 0.

### Smoke test (CPU, a few minutes)

A toy base first: the `v9.23` branch's own smoke test (its README) gives `runs/v9/last.pt` on `data/toy`. Then on `v10`:

```bash
python camera.py runs/v9/last.pt cameras_toy toy quiet=toy:data/toy/val/seq100
T='base=runs/v9/last.pt cameras={"toy":"cameras_toy/toy.yaml"} data.sets={"toy":{"root":"data/toy","skip":[0,2]}}
   data.crop=64 data.min_events=50 data.workers=2 decoder.width=64 decoder.heads=4 loss.grid=32 loss.quiet_pixels=512
   train.batch=2 train.val_clips=4'
python train.py $T train.steps=200 train.save_every=100 train.out=runs/toy_v10
python generate.py --base runs/v9/last.pt --decoder runs/toy_v10/last.pt --camera cameras_toy/toy.yaml --dataset toy \
       --seq data/toy/val/seq100 --stride 2 --out streams/D/seq100.npz
python fit.py $T fit.clips=2 fit.iters=30
```

---

## 6. Generate

```bash
# run B: raw path, fixed camera (seeds 0, 1, 2 for repeatability)
python generate.py --base runs/v9.23/last.pt --camera cameras/eds.yaml --dataset eds --seq my_video/ --out streams/B/seq.npz
# run D: with the decoder (same seed = same note draws as B)
python generate.py --base runs/v9.23/last.pt --decoder runs/v10/snap_12k.pt --camera cameras/eds.yaml --dataset eds \
       --seq my_video/ --out streams/D12k/seq.npz
# run F: D without background
python generate.py ... --decoder ... --set background_on_hz=0 background_off_hz=0
# grid test: 256 steps at least instead of 128
python generate.py ... --grid 256 --max-steps 512
```

`my_video/` needs only `frames/` and `frame_ts.npy`. `--stride k` uses every k-th frame. Output: `t` (s, float64), `x`, `y`
(int16), `p` (int8 ±1), `s` (0 contrast, 1 background). The camera keeps its state over the whole sequence. `--seed` sets the
note draws and the background. It prints ms per gap for the frozen model (with its path), the decoder, crossing
extraction (with background candidates), sorting with the dead time, and the peak GPU memory.

### Checkpoint selection

```bash
# STREAMS/<run>/<sequence folder name>.npz, every run at the same stride; A = v9.23 at seeds 0, 1, 2
python coverage.py --seqs data/hqevfi/val/seq_a data/eds/val/seq_b --streams streams \
       --ref A_s0 A_s1 A_s2 --cands D3k D6k D9k D12k --stride 1
```

It prints one row per run (matched band recall 3–11, 3–5, 6–11; precision overall and in the band; quiet false positives;
matched and native pair F1; count error; native count ratio; events per active pixel; retained share; deficit), the
reference range and the selected checkpoint. Source validation only: DSEC stays a transfer evaluation.

### Event-guided frame interpolation

`eval_interp.py` is `v9.23`'s (note path with real events, see the `v9.23` branch); it does not use the `v10` decoder.

---

## 7. Main knobs

| Key | Effect |
|---|---|
| `base` | The frozen `v9.23` checkpoint |
| `cameras` | Camera profile per dataset (`camera.py`) |
| `data.sets` | `root`, `skip: [lo, hi]`, `weight`, `gamma`; same names and order as the base |
| `data.gaps` | Gaps per clip (5: one warm-up + four scored) |
| `data.crop`, `data.min_events` | Training crop (256 px; a multiple of 64 keeps the windows unpadded); events a retried crop needs (1,500) |
| `decoder.width`, `heads`, `depth`, `cross`, `window` | 256, 8, 4 blocks, cross-attention in blocks 2 and 4, windows of 8×8 tokens |
| `loss.grid` | Base-path steps per gap for training (128; a multiple of 4) |
| `loss.guard_s` | Quiet term: time kept free after and before each event (0.5 ms; at least the dead time) |
| `loss.quiet_pixels` | Pixels per clip with the quiet term (4,096) |
| `loss.huber` | Huber transition in thresholds (1.0) |
| `train.*` | `lr` 2e-4, `wd` 0.05, `steps` 30k, `warmup` 1k, `save_every` 1k, `val_clips` 32 per dataset and skip end |
| `fit.*` | Run C: `clips`, `K`, `iters`, `lr` |
| `generate.py --grid`, `--max-steps`, `--set` | Base-path floor (128) and ceiling (256) per gap; camera overrides |

---

## 8. Status

Verified here (CPU, toy data), `v10`: the checks above; toy runs of every script, 2-process DDP (gloo).
Not tested: real data, the real `v9.23` checkpoint and ViT-B weights on GPU, speed and memory at 640×480.

Known limits:
- Two passages per pixel and gap cannot change the net brightness change between the two frames: that stays `v9.23`'s.
- The event term takes `U(t_{i−1})` as the previous crossing level; noise, crossings hidden in dead time and unknown
  starting references make it approximate (soft constraints).
- The quiet term alone cannot tell a signal held exactly at a threshold from a later arrival: check crossing times in
  generated streams.
- Gap-end activity in `coverage.py` is a placeholder until it matches the `v9.23` diagnostic definition.
