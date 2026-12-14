#!/usr/bin/env bash
# Audit the locked dependency set with pip-audit.
# Fails on any known vulnerability that is not listed in .pip-audit-baseline.
set -euo pipefail

cd "$(dirname "$0")/.."
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

uv export --frozen --no-hashes --all-extras --no-emit-project \
  --format requirements-txt -o "$tmp/requirements.txt" >/dev/null

# The CPU-only torch wheel carries a local version (2.15.0+cpu) that PyPI's
# advisory data does not know, so pip-audit would skip torch. Audit it as the
# upstream release it is built from.
sed -i -E 's/^(torch==[^ ;+]+)\+cpu/\1/' "$tmp/requirements.txt"

ignore_args=()
while read -r id _; do
  [[ -z "$id" || "$id" == \#* ]] && continue
  ignore_args+=(--ignore-vuln "$id")
done < .pip-audit-baseline

uv run pip-audit \
  --requirement "$tmp/requirements.txt" \
  --no-deps --disable-pip \
  --progress-spinner off \
  --desc on \
  "${ignore_args[@]}"
