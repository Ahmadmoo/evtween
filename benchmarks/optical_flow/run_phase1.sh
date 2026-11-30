#!/usr/bin/env bash
# Phase 1 of the optical-flow benchmark (MVSEC): download, convert, generate events, check them.
# Run from anywhere; every step is resumable (rerun the same command after an interruption).
#
#   bash benchmarks/optical_flow/run_phase1.sh            # all steps
#   bash benchmarks/optical_flow/run_phase1.sh smoke      # one step: download | prepare | smoke | generate | check
#
# Settings (environment variables, defaults in brackets):
#   EVTWEEN_DATA      data root for downloads and converted sequences [/u/marmary/airlab_v2e/evtween/data]
#   METHODS           simulators to run [v2e evis_core dvs_voltmeter fracevent evtween_v8.2_student]
#   EVTWEEN_ROW       learned Evtween sensor row used for MVSEC (the checkpoint has no MVSEC row) [eds]
#   GPU_JOBS          concurrent GPU processes [4]
#   JOBS              concurrent CPU tasks (v2e, dvs_voltmeter, evis_core) [CPUs - GPU_JOBS]; lower it if memory runs out
#   SPLITS            splits to generate, test first (small) then train (outdoor_day2, long) ["test train"]
#   SMOKE_SEQ         sequence used by the smoke test (2 s from 10 s on) [indoor_flying1]
# Generated events go to <repo>/data_test_evt/mvsec/<split>/<method>/<sequence>/events.npz.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export EVTWEEN_DATA="${EVTWEEN_DATA:-/u/marmary/airlab_v2e/evtween/data}"
METHODS="${METHODS:-v2e evis_core dvs_voltmeter fracevent evtween_v8.2_student}"
EVTWEEN_ROW="${EVTWEEN_ROW:-eds}"
GPU_JOBS="${GPU_JOBS:-4}"
JOBS="${JOBS:-}"
SPLITS="${SPLITS:-test train}"
SMOKE_SEQ="${SMOKE_SEQ:-indoor_flying1}"
STEP="${1:-all}"
FLOW="$REPO/benchmarks/optical_flow"
GEN="$REPO/benchmarks/event_generation/generate_event_streams_v3_fast.py"
cd "$REPO"

step() { [[ "$STEP" == all || "$STEP" == "$1" ]]; }

if step download; then
  echo "== 1. download MVSEC -> $EVTWEEN_DATA/mvsec_raw"
  python "$FLOW/download_mvsec.py" --dest "$EVTWEEN_DATA"
fi

if step prepare; then
  echo "== 2. convert -> $EVTWEEN_DATA/mvsec/{train,test}/<sequence>"
  python "$FLOW/prepare_mvsec.py" --src "$EVTWEEN_DATA"
fi

if step smoke; then
  # 2 s of $SMOKE_SEQ as a separate dataset, so every simulator (and the Evtween sensor row)
  # is tried in minutes before the long runs. Outputs: data_test_evt/mvsec_smoke/test/...
  echo "== smoke test: every method on 2 s of $SMOKE_SEQ"
  python "$FLOW/prepare_mvsec.py" --src "$EVTWEEN_DATA" --out "$EVTWEEN_DATA/mvsec_smoke" \
      --train --test "$SMOKE_SEQ" --window "$SMOKE_SEQ=10:12"
  # shellcheck disable=SC2086
  python "$GEN" mvsec_smoke test --methods $METHODS --gpu-jobs "$GPU_JOBS" \
      --evtween-sensor "mvsec_smoke=$EVTWEEN_ROW"
  python "$FLOW/check_flow_events.py" mvsec_smoke test --samples 4
fi

if step generate; then
  for split in $SPLITS; do
    echo "== 3. generate events: mvsec/$split"
    # shellcheck disable=SC2086
    python "$GEN" mvsec "$split" --methods $METHODS --gpu-jobs "$GPU_JOBS" ${JOBS:+--jobs "$JOBS"} \
        --evtween-sensor "mvsec=$EVTWEEN_ROW"
  done
fi

if step check; then
  for split in $SPLITS; do
    echo "== 4. check events: mvsec/$split"
    python "$FLOW/check_flow_events.py" mvsec "$split"
  done
fi
