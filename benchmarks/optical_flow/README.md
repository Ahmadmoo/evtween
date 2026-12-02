# Optical-flow benchmark (MVSEC, FracEvent's protocol)

One EV-FlowNet-style network is trained per simulator on events generated from the **same MVSEC
`outdoor_day2` APS frames**, and every network is tested on **real** events (`outdoor_day1`,
`indoor_flying1-3`, dt = 1 and dt = 4). Only the event source changes. Before any training, quick
no-training checks run on events generated from the test sequences.

## Protocol decisions
| Item | Choice |
|---|---|
| Data | MVSEC left DAVIS346 camera, 346x260, APS frames at their own times (no crop, resize or interpolation) |
| Train / test | `outdoor_day2` / `outdoor_day1`, `indoor_flying1`, `indoor_flying2`, `indoor_flying3` (as FracEvent) |
| `outdoor_day2` parts | prepared as 22 parts of ~30 s (`outdoor_day2_s00`..`_s21`, boundary frame shared, every real event in one part): v2e makes ~10x the real events, billions on the whole sequence, more than 128 GB of memory; parts also run in parallel |
| Simulators | v2e, evis_core, dvs_voltmeter, fracevent (its `configs/davis346.yaml`), evtween_v8.2_student; any other with `--methods` |
| Baseline settings | public / default settings of each simulator, as in FracEvent |
| Evtween sensor | the checkpoint has no MVSEC row; `EVTWEEN_ROW` (default `eds`) picks one of its learned rows; stated in the paper |
| Flow network | EV-FlowNet (released design), self-supervised (photometric + smoothness), FracEvent Table S8 settings; real-event control trained here (FracEvent released no weights); 3 seeds per source in phase 2 |

## Phase 1: data and events
One command runs every step (each step is resumable; rerun after an interruption):
```bash
cd /u/marmary/airlab_v2e/evtween_bnchmark
bash benchmarks/optical_flow/run_phase1.sh            # download, prepare, smoke, generate, check
```
or step by step:
```bash
# 1. download -> .../evtween/data/mvsec_raw/   (needs: pip install rosbags h5py "gdown>=5")
#    data: ROS bags from the MVSEC lab server (no quota, resumable), converted to <seq>_data.hdf5 (bag deleted after);
#    ground-truth flow: Google Drive, evaluation sequences only (training is self-supervised)
python benchmarks/optical_flow/download_mvsec.py --dest /u/marmary/airlab_v2e/evtween/data
#    optional check of the converter: indoor_flying2 exists both ways
python benchmarks/optical_flow/download_mvsec.py --dest /tmp/mvsec_check --sequences indoor_flying2 --flow-sequences
python benchmarks/optical_flow/mvsec_bag.py compare /tmp/mvsec_check/mvsec_raw/indoor_flying2_data.hdf5 \
    /u/marmary/airlab_v2e/evtween/data/mvsec_raw/indoor_flying2_data.hdf5

# 2. convert -> /u/marmary/airlab_v2e/evtween/data/mvsec/{train,test}/<sequence>/ (frames, frame_ts, ev_*.npy)
python benchmarks/optical_flow/prepare_mvsec.py --src /u/marmary/airlab_v2e/evtween/data

# 3. smoke test: every method on 2 s of indoor_flying1 (minutes) before the long runs
bash benchmarks/optical_flow/run_phase1.sh smoke

# 4. events -> data_test_evt/mvsec/<split>/<method>/<sequence>/events.npz (test first, then train)
python benchmarks/event_generation/generate_event_streams_v3_fast.py mvsec test \
    --methods v2e evis_core dvs_voltmeter fracevent evtween_v8.2_student --gpu-jobs 4 --evtween-sensor mvsec=eds
python benchmarks/event_generation/generate_event_streams_v3_fast.py mvsec train \
    --methods v2e evis_core dvs_voltmeter fracevent evtween_v8.2_student --gpu-jobs 4 --evtween-sensor mvsec=eds

# 5. check: event counts vs real, ON fraction, events per dt=1 / dt=4 window, sample images
python benchmarks/optical_flow/check_flow_events.py mvsec test
python benchmarks/optical_flow/check_flow_events.py mvsec train
```
Reports: `reports/optical_flow/check_events/mvsec/<split>/<time>/`. FracEvent's reference counts on
`outdoor_day2`: real 466.41M, FracEvent 446.77M, DVS-Voltmeter 535.01M, v2e about 4.25x real.

## A new Evtween version
No code change is needed. Put the checkpoint at
`$EVTWEEN_WEIGHTS/<version>/student.pt` (default `<lab>/evtween-tides-compare/benchmarks/event_generation/checkpoints/evtween_versions/`)
and its code checkout at `<lab>/evtween_bnchmark-<version>` (or set `EVTWEEN_CHECKOUTS="<version>=/path/to/repo"`),
then generate only that method:
```bash
python benchmarks/event_generation/generate_event_streams_v3_fast.py mvsec test  --methods evtween_v8.5_student --evtween-sensor mvsec=eds
python benchmarks/event_generation/generate_event_streams_v3_fast.py mvsec train --methods evtween_v8.5_student --evtween-sensor mvsec=eds
```
Each Evtween output records its sensor row and checkpoint (size and modification time) in `sensor.json`; when
either changes (a newer snapshot of the same version, another `--evtween-sensor`), rerunning the command
regenerates it, and everything else is skipped.

## Before training: Option 1 and Option 2
How every method's test events behave for optical flow, without training any network.
Results: `benchmarks/notebook/option1_option2_watch.ipynb` (newest run of each option).

**Option 1: warp with ground-truth flow** (`option1_warp.py`; ground truth per window: `flow_gt.py`)
```bash
python benchmarks/optical_flow/option1_warp.py mvsec                 # all windows, dt = 1, 4 and 8 (~30-45 min)
python benchmarks/optical_flow/option1_warp.py mvsec --stride 4      # every 4th window: a quick first look
python benchmarks/optical_flow/option1_warp.py mvsec --methods evtween_v8.4_student   # one new version (+ real)
```
For every window between APS frames, each source's events are moved back to the window start along MVSEC's
ground-truth flow (scaled or chained exactly as in EV-FlowNet's evaluation code). Scores, per window, then
mean over windows and over the four test sequences:
- `fwl`: sharpness after / before warping (Flow Warp Loss, Stoffregen et al. 2020; both images blurred ~1 px);
  higher = event timing more consistent with the true motion;
- `fwl_same_count`: every source (real included) thinned to the same number of events in each window, so a
  method is not rewarded for making more events;
- `similarity_to_real`: correlation of the warped event image with the real one;
- `*_vs_real`: per-window ratio to the real events;
- **`gain_share_same_count`** (main number): the sharpening gain (FWL - 1) as a share of the real events' gain,
  per sequence (1 = as motion-consistent as the real camera, 0 = none). FWL stays near 1 on MVSEC, so ratios of
  FWL itself hide large differences. Empty when the real gain is below 0.02 (too little motion, mostly dt = 1:
  objects move only 1-2 px per frame, so rely on dt = 4 and 8);
- `timing.csv`: share of each source's events per tenth of the frame interval, distinct timestamps per event.
`--resummarize <run folder>` rebuilds summary.csv of an earlier run from its windows.csv.
Evaluation region as EV-FlowNet: 256 x 256 central crop, car hood excluded outdoors, valid ground truth only;
outdoor_day1 on its standard section (800 frames from 222.4 s; `--interval` to change).
Output: `reports/optical_flow/option1_warp/mvsec/test/<time>/` (summary.csv, windows.csv, figures/).

**Option 2: pretrained E-RAFT** (`option2_eraft.py`)
```bash
# gate first: real events (+ one method) on outdoor_day1, a few minutes
python benchmarks/optical_flow/option2_eraft.py mvsec --sequences outdoor_day1 --methods fracevent
# everything: both models, all sources and sequences
python benchmarks/optical_flow/option2_eraft.py mvsec
```
E-RAFT (Gehrig et al. 3DV 2021, trained on real MVSEC events) runs with its own released model, voxel-grid and
event code: 45 Hz model on windows between APS frames (dt = 1, 5 bins), 20 Hz model on windows between
ground-truth steps (15 bins), warm start, 256 x 256 centre crop, E-RAFT's outdoor_day1 sections. Scores per
window: flow error against ground truth (dense; sparse at the real events' pixels; 1PE / 3PE / outliers) and
`epe_to_real` = difference between the flow from the method's events and from the real events.
**Gate:** on the real outdoor_day1 events the dense / sparse EPE (`gate.csv`) must be close to E-RAFT's paper,
0.27 / 0.24 (45 Hz) and 0.47 / 0.46 (20 Hz).
First run: E-RAFT is cloned to `~/.cache/evtween/E-RAFT` (or `$ERAFT_ROOT`) and its MVSEC checkpoints are
downloaded there. GPU: all (sequence, source) streams of a step run as one batch; `--threads` CPU threads
prepare the next step meanwhile.
`--same-count`: a second run where every method's events are thinned to the real event count of each window
before E-RAFT (folder `<time>-same-count`), so event density neither helps nor hurts; the notebook shows both.
**Read outdoor_day1 first:** it is the only sequence inside E-RAFT's training domain (real-event error 0.28 px;
1.4-2.3 px indoors, where agreement with the real events' flow says little about motion).
Output: `reports/optical_flow/option2_eraft/mvsec/test/<time>/` (summary.csv, gate.csv, ci.csv, windows.csv, figures/).

**Confidence intervals** (`flow_stats.py`, `ci.csv` of both options): per-window difference between every two
sources, 95 % interval from a block bootstrap over consecutive windows (neighbouring windows are correlated);
`*` in the notebook = the interval excludes 0. Older runs: `--resummarize <run folder>` adds ci.csv.

## EV-FlowNet: FracEvent's real-event control and Option 3a
FracEvent released only its simulator (github.com/bonaparte233/fracevent), no flow code or weights, so the
EV-FlowNet of its optical-flow protocol is trained here (`evflownet.py`, `evflownet_data.py`,
`train_evflownet.py`). Network and loss follow the released EV-FlowNet code (4 encoder stages, 2 residual
blocks, 4 decoder stages with skips, flow at 4 scales = tanh x 256; Charbonnier photometric loss on the warped
next APS frame, alpha 0.45, eps 1e-3, plus 0.5 x smoothness, batch norm); training settings are FracEvent's
Table S8: 300k steps, batch 8, random 256 x 256 crops, horizontal flips, no rotation, random frame gaps
{2, 4, ..., 12}, Adam 1e-5, weight decay 1e-4, x0.8 every 4 epochs, event image = ON / OFF counts + latest ON /
OFF timestamps, APS frames in 0-255. The APS frames are always the real ones; only the events change.

```bash
# 1. smoke test (minutes): a few hundred steps, check the loss falls and the data wait stays small
python benchmarks/optical_flow/train_evflownet.py --source real --steps 300 --out /tmp/evfn_smoke
# 2. the real-event control (300k steps; resumes from last.pt after an interruption)
python benchmarks/optical_flow/train_evflownet.py --source real --seed 0
#    more seeds can share the GPU: give each process fewer data workers, e.g. --workers 5
# 3. gate: the control on the real test events vs FracEvent's "Real MVSEC" row
python benchmarks/optical_flow/option3a_evflownet.py mvsec --methods real
# 4. Option 3a: the same frozen network on every method's test events, dt = 1 and 4 (then --same-count)
python benchmarks/optical_flow/option3a_evflownet.py mvsec
python benchmarks/optical_flow/option3a_evflownet.py mvsec --same-count
```
Training output: `reports/optical_flow/evflownet/mvsec/<source>/seed<k>/` (config.json, log.csv with loss,
learning rate, samples/s and data wait, last.pt for resuming, step_<n>.pt every 50k steps, final.pt).
The data-loader workers only cut events and load frames (`--workers`, default CPUs - 2); the GPU builds the
event images of each batch; bf16 autocast (`--no-amp` for fp32), `--compile` for torch.compile.
A method's `events.npz` is unpacked once to `<sequence>/npy/` next to it, so workers memory-map the streams.

**Gate** (`gate.csv`): AEE at the pixels with events and valid ground truth (EV-FlowNet's protocol, car hood
rows >= 190 of the crop left out outdoors) should come close to FracEvent's real row: dt = 1: 0.55 / 1.03 /
1.60 / 1.48 (outdoor_day1, indoor_flying1-3; mean 1.17); dt = 4: 1.53 / 3.14 / 5.49 / 4.52 (mean 3.67).
**Option 3a** (`option3a_evflownet.py`, options as Options 1-2: `--methods`, `--sequences`, `--dts`,
`--same-count`, `--max-windows`, `--checkpoint`): main numbers `epe_real` (error against ground truth at the
pixels where the REAL events fire, the same pixels for every source) and `epe_to_real` (difference from the
flow predicted from the real events); also `epe_own` (at the source's own event pixels), outliers (> 3 px and
> 5 %), a `zero_flow` row and confidence intervals. Output:
`reports/optical_flow/option3a_evflownet/mvsec/test/<time>[-same-count]/`; the notebook shows it after Option 2.

## Phase 2 (later): the training stage
`train_evflownet.py --source <method>` for every simulator x 3 seeds, each scored on the real test events with
the same protocol as the gate (`option3a_evflownet.py --methods real --checkpoint <run>/final.pt`), plus the
real-event control and the zero-flow row: FracEvent's Table 5 for our methods.
