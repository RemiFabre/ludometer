#!/usr/bin/env bash
# Runs inside a cloud job, from the private source bundle (see ludometer/cloud/fleet.py).
# The job's visible command only downloads the bundle and runs this file, so nothing
# about the project shows in the shared namespace (Remi's rule of 2026-12-18).
set -euo pipefail
cd /work/tree
pip install -q --no-cache-dir numpy >/dev/null
if [ "${RLX_CUDA:-0}" = "1" ]; then
  pip install -q --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu124 >/dev/null
else
  pip install -q --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu >/dev/null
fi
export PYTHONPATH=/work/tree OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
RLX_ENGINE_ARGS=""
if [ "${RLX_RUST:-0}" = "1" ]; then
  # The Rust engine (rust/ludometer-engine -> the ludometer_rs extension): a
  # toolchain install plus a release build, ~2-3 minutes of an 8-hour job.
  t_rust=$(date +%s)
  apt-get update -qq >/dev/null 2>&1 && apt-get install -y -qq curl build-essential >/dev/null 2>&1 || true
  curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal >/dev/null 2>&1
  . "$HOME/.cargo/env"
  pip install -q --no-cache-dir maturin >/dev/null
  (cd rust/ludometer-engine && maturin build --release -o /work/wheels >/dev/null 2>&1) || { echo "[rl-experiment] rust build FAILED"; exit 7; }
  pip install -q --no-cache-dir /work/wheels/ludometer_rs-*.whl >/dev/null
  python -c "import ludometer_rs; print('[rl-experiment] engine built in', $(date +%s)-$t_rust, 's')"
  RLX_ENGINE_ARGS="--engine rust"
fi
if [ -n "${RLX_ASSET:-}" ]; then
python - <<'PY'
import os
from huggingface_hub import hf_hub_download
# comma-separated: the first is the positions file, the rest are extras
for name in os.environ["RLX_ASSET"].split(","):
    p = hf_hub_download(os.environ["RLX_SRC_REPO"], name, repo_type="dataset", local_dir="/work/assets")
    print("[rl-experiment] asset", p)
PY
RLX_ASSET="${RLX_ASSET%%,*}"
fi
if [ "${RLX_ENTRY:-generator}" = "bench" ]; then
  exec python -m ludometer.cloud.bench --run "$RLX_RUN" --weights "$RLX_WEIGHTS" $RLX_EXTRA
fi
if [ "${RLX_ENTRY:-generator}" = "atlas" ]; then
  mkdir -p /work/out
  exec python -m ludometer.opening.atlas label --positions "/work/assets/$RLX_ASSET" \
    --net "$RLX_RUN=hub:$RLX_RUN" --weights "$RLX_WEIGHTS" --device cuda --workers "$RLX_WORKERS" \
    --upload "$RLX_SHARDS" --out "/work/out/atlas-$RLX_RUN-$RLX_TAG.npz" $RLX_EXTRA
fi
if [ "${RLX_ENTRY:-generator}" = "gate" ]; then
  # A match on the job's CPUs: RLX_ASSET lists the checkpoints (downloaded to
  # /work/assets), RLX_EXTRA is the gauntlet's own arguments (specs point at
  # /work/assets/<name>); the result json goes to the shards repo under gates/.
  mkdir -p /work/out
  python -m ludometer.eval.gauntlet --workers "$RLX_WORKERS" --nice 0 --quiet \
    --json "/work/out/gate-$RLX_TAG.json" $RLX_EXTRA
  python - <<'PY'
import os
from ludometer.cloud.hub import hub_from_spec
hub = hub_from_spec(os.environ["RLX_SHARDS"], os.environ.get("HF_TOKEN"))
name = f"gates/{os.environ['RLX_RUN']}-{os.environ['RLX_TAG']}.json"
hub.put(f"/work/out/gate-{os.environ['RLX_TAG']}.json", name)
print("[rl-experiment] uploaded", name)
PY
  exit 0
fi
if [ "${RLX_ENTRY:-generator}" = "label_rs" ]; then
  mkdir -p /work/out
  exec python -m ludometer.cloud.label_rs --positions "/work/assets/$RLX_ASSET" --net "hub:$RLX_RUN" \
    --weights "$RLX_WEIGHTS" --device cuda --half --upload "$RLX_SHARDS" \
    --out "/work/out/labels-$RLX_RUN-$RLX_TAG.npz" $RLX_EXTRA
fi
if [ "${RLX_ENTRY:-generator}" = "label" ]; then
  exec python -m ludometer.cloud.label run --positions "/work/assets/$RLX_ASSET" --run "$RLX_RUN" \
    --shards "$RLX_SHARDS" --weights "$RLX_WEIGHTS" --tag "$RLX_TAG" --workers "$RLX_WORKERS" $RLX_EXTRA
fi
exec python -m ludometer.cloud.generator --run "$RLX_RUN" --shards "$RLX_SHARDS" \
  --weights "$RLX_WEIGHTS" --tag "$RLX_TAG" --workers "$RLX_WORKERS" --block "$RLX_BLOCK" $RLX_ENGINE_ARGS $RLX_EXTRA
