#!/usr/bin/env bash
# Send a health check and a prediction to the service (default: local port 9696).
set -euo pipefail
cd "$(dirname "$0")"
URL="${1:-http://localhost:9696}"

echo "GET $URL/health"
curl --fail -s "$URL/health"; echo

echo "POST $URL/predict"
curl --fail -s "$URL/predict" \
  -H 'Content-Type: application/json' \
  -d @provider.json; echo
