#!/bin/bash
# Copy-only startup script for mvt-sst2-l4: no training. Prints the status table and the
# compressed results to serial port 2, then shuts the VM down after 25 minutes at the latest.
shutdown -h +25
stty -F /dev/ttyS1 115200 -ixon -ixoff clocal 2>/dev/null
cat > /opt/mvt_copy.sh <<'EOF'
export HOME=/root MVT_OWNER=Pranav MVT_RESULTS_ROOT=/opt/mvt_runs MVT_DATA_CACHE=/opt/mvt_cache HF_HOME=/opt/hf
echo "=== COPY START $(date -u)"
ls -la /opt/mvt_DONE
grep -E "===|Traceback" /var/log/mvt.log | tail -40
cd /opt/tune-off && source /opt/venv/bin/activate
git status --short | head; git rev-parse HEAD
python -m mvt status --task sst2 2>/dev/null
python -m mvt export --task sst2 --out /opt/mvt_export 2>/dev/null
python -m mvt validate --path /opt/mvt_export 2>/dev/null
du -sh /opt/mvt_runs /opt/mvt_export
cp /var/log/mvt.log /opt/mvt.log
tar -C /opt -cf - --exclude='*.tmp' mvt_runs mvt_export mvt.log | xz -9e > /opt/mvt_results.tar.xz
echo "ARCHIVE $(stat -c %s /opt/mvt_results.tar.xz) $(sha256sum /opt/mvt_results.tar.xz | cut -d' ' -f1)"
echo "=== B64 BEGIN"
base64 -w 120 /opt/mvt_results.tar.xz | awk '{printf "@%05d %s\n", NR, $0}'
echo "=== B64 END"
EOF
setsid nohup bash -c 'bash /opt/mvt_copy.sh > /dev/ttyS1 2>&1' > /dev/null 2>&1 &
