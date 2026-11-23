#!/usr/bin/env bash
# Block 2, Step 4 setup: make bootcamp-worker's kubelet enter memory pressure after ~1GiB of
# extra usage, instead of waiting for your whole machine to run out of RAM.
# Backs up the kubelet config; undo with ./step4-restore-kubelet.sh
set -euo pipefail
NODE=bootcamp-worker
CFG=/var/lib/kubelet/config.yaml

cap_ki=$(kubectl get node "$NODE" -o jsonpath='{.status.capacity.memory}' | tr -dc 0-9)
cap_mi=$(( cap_ki / 1024 ))
# Same formula as the kubelet: working set = memory.current - inactive_file (node's root cgroup)
ws_mi=$(docker exec "$NODE" sh -c 'c=$(cat /sys/fs/cgroup/memory.current); i=$(awk "/^inactive_file /{print \$2}" /sys/fs/cgroup/memory.stat); echo $(( (c - i) / 1048576 ))')
avail_mi=$(( cap_mi - ws_mi ))
thr_mi=$(( avail_mi - 1024 ))
echo "capacity=${cap_mi}Mi  working_set=${ws_mi}Mi  memory.available=${avail_mi}Mi"
echo "-> evictionHard memory.available<${thr_mi}Mi  (pressure after ~1GiB more usage on the node)"

docker exec "$NODE" sh -c "test -f $CFG.bootcamp-bak || cp $CFG $CFG.bootcamp-bak"
docker exec "$NODE" sed -i '/memory.available/d' "$CFG"
if docker exec "$NODE" grep -q '^evictionHard:' "$CFG"; then
  docker exec "$NODE" sed -i "/^evictionHard:/a\\  memory.available: \"${thr_mi}Mi\"" "$CFG"
else
  docker exec "$NODE" sh -c "printf 'evictionHard:\n  memory.available: \"${thr_mi}Mi\"\n' >> $CFG"
fi

echo "== kubelet evictionHard now:"
docker exec "$NODE" sed -n '/^evictionHard:/,/^[^ ]/p' "$CFG" | sed '$d'
docker exec "$NODE" systemctl restart kubelet
sleep 5
kubectl wait --for=condition=Ready "node/$NODE" --timeout=90s
kubectl get node "$NODE" -o jsonpath='{range .status.conditions[?(@.type=="MemoryPressure")]}MemoryPressure={.status}{"\n"}{end}'
