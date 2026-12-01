#!/usr/bin/env bash
# Clone the official AerialVG repository at the exact commit used by R0.1.
#
# The checkout is deliberately kept OUT of git (see .gitignore) because it is a
# third-party repository; only this script and the recorded commit are versioned.
set -euo pipefail
cd "$(dirname "$0")/../.."

COMMIT="db33e1dc733911853c5e132394d2e00b024334db"
DEST="third_party/AerialVG"

if [ -d "$DEST/.git" ]; then
    echo "[bootstrap] $DEST already exists"
    git -C "$DEST" rev-parse HEAD
    exit 0
fi

mkdir -p third_party
echo "[bootstrap] cloning Ideal-ljl/AerialVG @ $COMMIT"
git clone https://github.com/Ideal-ljl/AerialVG.git "$DEST"
git -C "$DEST" checkout "$COMMIT"

echo "[bootstrap] done"
git -C "$DEST" log -1 --format='%H %ci %s'
