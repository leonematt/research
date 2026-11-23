#!/usr/bin/env bash
# Block 1, Step 3 drill: hard loss of the zone-a node (docker stop = power pulled).
# Prints a timeline every 5s: node Ready condition, taints, ready endpoints,
# pod placement, and client-visible failures from a prober pod in zone-b.
# Write your prediction in notes/drill-log.md BEFORE running this.
set -uo pipefail
cd "$(dirname "$0")"
NODE=bootcamp-worker
DURATION="${DURATION:-420}"   # seconds to watch after the node dies

echo "== starting prober in zone-b (5 req/s against the api Service)"
kubectl -n bootcamp delete pod prober --ignore-not-found --wait=true >/dev/null
kubectl -n bootcamp run prober --image=curlimages/curl --restart=Never \
  --overrides='{"spec":{"nodeSelector":{"topology.kubernetes.io/zone":"zone-b"}}}' \
  --command -- sh -c 'while true; do c=$(curl -s -m 1 -o /dev/null -w "%{http_code}" http://api/hostname); if [ "$c" = 200 ]; then echo ok; else echo "FAIL $c"; fi; sleep 0.2; done' \
  >/dev/null 2>&1
kubectl -n bootcamp wait --for=condition=Ready pod/prober --timeout=60s >/dev/null

line() {
  local t=$1 ready taints ep pods fails
  ready=$(kubectl get node "$NODE" -o jsonpath='{.status.conditions[?(@.type=="Ready")].status}')
  taints=$(kubectl get node "$NODE" -o jsonpath='{range .spec.taints[*]}{.key}:{.effect}{" "}{end}' | sed 's#node.kubernetes.io/##g; s/ $//')
  ep=$(kubectl -n bootcamp get endpointslices -l kubernetes.io/service-name=api -o json \
       | jq '[.items[].endpoints[]? | select(.conditions.ready==true)] | length')
  pods=$(kubectl -n bootcamp get pods -l app=api -o json | jq -r '
    [.items[] | {n: (.spec.nodeName // "none"), d: (.metadata.deletionTimestamp != null)}] as $p
    | "zone-a=\([$p[] | select(.n=="bootcamp-worker"  and (.d|not))] | length)"
    + " zone-a-terminating=\([$p[] | select(.n=="bootcamp-worker" and .d)] | length)"
    + " zone-b=\([$p[] | select(.n=="bootcamp-worker2" and (.d|not))] | length)"
    + " pending=\([$p[] | select(.n=="none")] | length)"')
  fails=$(kubectl -n bootcamp logs prober --since=5s 2>/dev/null | grep -c FAIL)
  printf 'T+%3ss  Ready=%-7s ep-ready=%s  %s  fails/5s=%-3s taints=[%s]\n' \
    "$t" "${ready:-?}" "$ep" "$pods" "$fails" "$taints"
}

echo "== baseline"
line 0
sleep 5; line 0

echo
echo "== $(date +%T)  docker stop $NODE   (power pulled on zone-a)"
docker stop "$NODE" >/dev/null
t0=$(date +%s)
while :; do
  now=$(( $(date +%s) - t0 ))
  line "$now"
  (( now >= DURATION )) && break
  sleep 5
done

echo
echo "== final placement"
./zones.sh
echo
kubectl -n bootcamp get pods -l app=api \
  -o custom-columns=POD:.metadata.name,NODE:.spec.nodeName,DELETING:.metadata.deletionTimestamp
echo
echo "$NODE is still stopped on purpose. Don't 'docker start' it until we debrief."
