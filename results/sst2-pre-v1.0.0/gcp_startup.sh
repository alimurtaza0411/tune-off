#!/bin/bash
stty -F /dev/ttyS1 115200 -ixon -ixoff clocal 2>/dev/null
# Startup script for the mvt-sst2-l4 VM. Runs at every boot: installs the code once, then
# runs (or resumes) the full SST-2 grid. Finished trials are skipped, so a reboot is safe.
# The VM shuts itself down when everything is done, to stop the GPU billing.
cat > /opt/mvt_job.sh <<'EOF'
set -x
export HOME=/root
for u in https://github.com https://pypi.org https://download.pytorch.org; do
  echo "NETCHECK $u $(curl -sS -m 20 -o /dev/null -w '%{http_code} %{time_total}s' $u 2>&1)"
done
getent hosts github.com
if [ ! -f /opt/tune-off/pyproject.toml ]; then
  rm -rf /opt/tune-off
  timeout 600 git clone -b pranav/sst2-task https://github.com/alimurtaza0411/tune-off /opt/tune-off
fi
cd /opt/tune-off && git checkout -q 6d8c9903941f11ee8af031d17388df4ffa77947a
if [ ! -f /opt/venv/.mvt_ok ]; then
  rm -rf /opt/venv
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh
  /usr/local/bin/uv venv -p 3.13 /opt/venv
  export VIRTUAL_ENV=/opt/venv
  /usr/local/bin/uv pip install -e '.[tasks]' 'torch==2.10.*' --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
  /usr/local/bin/uv pip install \
    https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0+cu12torch2.10cxx11abiTRUE-cp313-cp313-linux_x86_64.whl \
    https://github.com/state-spaces/mamba/releases/download/v2.3.2.post1/mamba_ssm-2.3.2.post1+cu12torch2.10cxx11abiTRUE-cp313-cp313-linux_x86_64.whl \
    && touch /opt/venv/.mvt_ok
fi
source /opt/venv/bin/activate
export MVT_OWNER=Pranav MVT_RESULTS_ROOT=/opt/mvt_runs MVT_DATA_CACHE=/opt/mvt_cache HF_HOME=/opt/hf
nvidia-smi
python -m mvt info
set +x
PIDS=""
# The 4 cells run in parallel on the one GPU (staggered so the dataset cache is built once).
for cell in "8m 0.25" "8m 1.0" "2m 0.25" "2m 1.0"; do
  set -- $cell
  ( echo "=== START sst2 fraction=$2 scale=$1 $(date -u)"
    python -m mvt run --task sst2 --fraction $2 --scale $1 && echo "=== CELL DONE fraction=$2 scale=$1 $(date -u)" \
      || echo "=== RUN FAILED fraction=$2 scale=$1 $(date -u)" ) &
  PIDS="$PIDS $!"
  sleep 90
done
( while true; do echo "GPU $(date -u +%H:%M) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader) load=$(cut -d' ' -f1 /proc/loadavg)"; sleep 600; done ) &
GPULOG=$!
wait $PIDS
kill $GPULOG
python -m mvt status --task sst2
python -m mvt export --task sst2 --out /opt/mvt_export && python -m mvt validate --path /opt/mvt_export
echo "=== ALL DONE $(date -u)"
touch /opt/mvt_DONE
shutdown -h +5
EOF
setsid nohup bash -c 'bash /opt/mvt_job.sh 2>&1 | grep --line-buffered -v "HTTP Request" | tee -a /var/log/mvt.log > /dev/ttyS1' > /dev/null 2>&1 &
