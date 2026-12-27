#!/bin/sh
### Log in to GBAR once and keep the connection open for the other scripts. Run it yourself, in
### a terminal: it asks for your DTU password (and your key passphrase if ~/.ssh/gbar exists).
### Nothing you type is stored.
###
###   sh scripts/hpc/connect.sh          open, for up to 8 hours after last use
###   sh scripts/hpc/connect.sh --close  close it
###
### While it is open, anything running as you on this Mac can use the cluster as you. Sleep or a
### network change drops it; run this again.
set -eu
cd "$(dirname "$0")/../.."
. scripts/hpc/config.sh

if [ "${1:-}" = "--close" ]; then
    exec ssh -O exit -o ControlPath="$GENEFLOW_SOCKET" "$GENEFLOW_HOST"
fi
if ssh -O check -o ControlPath="$GENEFLOW_SOCKET" "$GENEFLOW_HOST" 2>/dev/null; then
    echo "already connected"
    exit 0
fi

set --
[ -f "$HOME/.ssh/gbar" ] && set -- -i "$HOME/.ssh/gbar" -o IdentitiesOnly=yes
ssh "$@" -M -f -N -o ControlPath="$GENEFLOW_SOCKET" -o ControlPersist=8h \
    -o ServerAliveInterval=60 "$GENEFLOW_HOST"
echo "connected to $GENEFLOW_HOST"
