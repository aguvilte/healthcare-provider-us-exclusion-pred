#!/usr/bin/env bash
# Build the image, create a local kind cluster and deploy the service.
set -euo pipefail
cd "$(dirname "$0")/.."

CLUSTER=mlzoomcamp-capstone
IMAGE=provider-exclusion:v1
METRICS_SERVER=https://github.com/kubernetes-sigs/metrics-server/releases/download/v0.8.0/components.yaml

docker build -t "$IMAGE" .

if ! kind get clusters | grep -qx "$CLUSTER"; then
  kind create cluster --name "$CLUSTER"
fi
k() { kubectl --context "kind-$CLUSTER" "$@"; }

# The autoscaler needs metrics-server; kind uses self-signed kubelet certificates.
k apply -f "$METRICS_SERVER"
k patch deployment metrics-server -n kube-system --type=strategic -p \
  '{"spec":{"template":{"spec":{"containers":[{"name":"metrics-server","args":["--cert-dir=/tmp","--secure-port=10250","--kubelet-preferred-address-types=InternalIP,ExternalIP,Hostname","--kubelet-use-node-status-port","--metric-resolution=15s","--kubelet-insecure-tls"]}]}}}}'

kind load docker-image "$IMAGE" --name "$CLUSTER"
k apply -f kube/deployment.yaml -f kube/service.yaml -f kube/hpa.yaml
k rollout restart deployment/provider-exclusion
k rollout status deployment/provider-exclusion --timeout=180s
k rollout status deployment/metrics-server -n kube-system --timeout=180s
k get pods,svc,hpa

echo
echo "Run: kubectl --context kind-$CLUSTER port-forward service/provider-exclusion 9696:80"
echo "Then: bash test.sh"
