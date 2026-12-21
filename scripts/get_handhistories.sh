#!/usr/bin/env bash
# Download the public PHH dataset (MIT licence) and keep only the 10,000 Pluribus hands
# (Brown & Sandholm 2019, Science, supplementary material).
set -euo pipefail
cd "$(dirname "$0")/.."
DEST=data/handhistories/phh-dataset
if [ ! -d "$DEST" ]; then
  git clone --depth 1 https://github.com/uoftcprg/phh-dataset.git "$DEST"
fi
echo "Pluribus hands: $(find "$DEST/data/pluribus" -name '*.phh' | wc -l)"
