#!/usr/bin/env bash
# Undo step4-setup-pressure.sh: restore the original kubelet config on bootcamp-worker.
set -euo pipefail
NODE=bootcamp-worker
CFG=/var/lib/kubelet/config.yaml
docker exec "$NODE" sh -c "test -f $CFG.bootcamp-bak && mv $CFG.bootcamp-bak $CFG"
docker exec "$NODE" systemctl restart kubelet
sleep 5
kubectl wait --for=condition=Ready "node/$NODE" --timeout=90s
echo "kubelet config restored"
