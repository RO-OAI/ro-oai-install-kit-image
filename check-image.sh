#!/usr/bin/env bash
# Run as the regular classroom user with a writable workspace and no network.
set -euo pipefail

image="$(docker image inspect --format '{{.Id}}' "$1")"
tmp="$(mktemp -d)"
cleanup() {
  if [[ -n "${cid:-}" ]]; then docker rm -fv "$cid" >/dev/null; fi
  rm -rf "$tmp"
}
trap cleanup EXIT

JUPYTER_TOKEN="$(python3 -c 'from secrets import token_urlsafe; print(token_urlsafe())')"
export JUPYTER_TOKEN
cid="$(docker run --pull=never --detach --network=none \
  --mount type=volume,destination=/home/jovyan/work --workdir /home/jovyan/work \
  --cap-drop=ALL --security-opt=no-new-privileges \
  -e JUPYTER_TOKEN -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MPLBACKEND=Agg "$image")"
unset JUPYTER_TOKEN
docker exec -i "$cid" /opt/jupyter/bin/python - < verify_notebook.py
docker rm -fv "$cid" >/dev/null
cid=""

# Inspect the same local build. The scanner gets the tar file, never the Docker socket.
docker save "$image" -o "$tmp/image.tar"
docker run --rm --volume "$tmp/image.tar:/input.tar:ro" \
  aquasec/trivy:0.77.0@sha256:6c905f47039ccead7e05e9c452b9a880e02d5a410d7eb6b70fa71fd9f7f54a36 \
  image --scanners vuln --offline-scan --input /input.tar --format json \
  --timeout 20m --no-progress --severity HIGH,CRITICAL > "$tmp/report.json"

# Fail closed on missing inventories, any critical issue, or a high with a vendor fix.
jq -e '([.Results[].Type] | contains(["debian", "python-pkg"]))' "$tmp/report.json" >/dev/null
jq -r '[.Results[].Vulnerabilities[]?] as $v |
  "High and critical findings: \($v|length)",
  ($v[] | select(.Severity=="CRITICAL" or (.FixedVersion // "")!="") |
   [.Severity,.VulnerabilityID,.PkgName,.InstalledVersion,.FixedVersion] | @tsv)' "$tmp/report.json"
jq -e 'all(.Results[].Vulnerabilities[]?;
  .Severity != "CRITICAL" and (.FixedVersion // "") == "")' "$tmp/report.json" >/dev/null
echo "Offline and vulnerability checks passed for $image"
