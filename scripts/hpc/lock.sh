#!/bin/sh
### Regenerate scripts/hpc/requirements.lock from pyproject.toml. Runs on the Mac, needs uv.
set -eu
cd "$(dirname "$0")/../.."
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
uv pip compile pyproject.toml --extra conditioning --python-version 3.11 \
    --python-platform x86_64-manylinux_2_28 --torch-backend cu126 --no-header -o "$tmp" >/dev/null
{
    echo '# Locked cluster environment: linux x86_64, Python 3.11, torch cu126. Regenerate with:'
    echo '#   sh scripts/hpc/lock.sh'
    cat "$tmp"
} > scripts/hpc/requirements.lock
echo "wrote scripts/hpc/requirements.lock"
