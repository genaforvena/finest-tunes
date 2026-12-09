#!/bin/sh
# Carry this plant's own files into its pinned release and re-render ONLY its tgft-* units.
# Never run a bare `mishe sync`: it renders the default mishe-* namespace and overwrites another plant.
set -eu
repo=$(cd "$(dirname "$0")/.." && pwd)
site=$repo/.mishe-tauftauf
rel=$site/runtime/current
python=${MISHE_PYTHON:-$HOME/mishe-tauftauf/.venv/bin/python}
cp "$repo/duties.json" "$rel/duties.json"
rm -rf "$rel/checks"; mkdir -p "$rel/checks"; cp "$repo"/checks/*.py "$rel/checks/"
# the generated human-typed relay unit runs this file, which belongs to Mishe itself, not to this repository
mishe_checkout=${MISHE_CHECKOUT:-$HOME/mishe-tauftauf}
cp "$mishe_checkout/checks/human-typed-relayed.py" "$rel/checks/"
env -u MISHE_TAUFTAUF_HOME MISHE_SEED_HOME="$site" MISHE_REPO="$repo" PYTHONPATH="$rel/src" \
  "$python" -m mishe_tauftauf --home "$site" \
  sync --repo "$repo" --pythonpath "$rel/src" --prefix tgft --unit-dir "$HOME/.config/systemd/user"
systemctl --user daemon-reload
