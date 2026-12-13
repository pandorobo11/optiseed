#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

# Sphinx compiles docs/locale/**/*.mo from the .po catalogs but never deletes
# them, so a compiled catalog whose .po was removed would keep serving the
# deleted translation, even with -E -a. Remove such orphaned .mo files first.
# Sphinx does not notice a vanished catalog in an incremental build either, so
# also drop that language's cached doctrees to have every page read again.
if [[ -d docs/locale ]]; then
    while IFS= read -r -d '' mo_file; do
        if [[ ! -f "${mo_file%.mo}.po" ]]; then
            echo "removing orphaned compiled catalog ${mo_file}"
            rm -f -- "$mo_file"
            language="${mo_file#docs/locale/}"
            language="${language%%/*}"
            rm -rf -- "docs/_build/doctrees/${language}"
        fi
    done < <(find docs/locale -type f -name '*.mo' -print0)
fi

uv run --group docs sphinx-build "$@" -W --keep-going -b html \
    -d docs/_build/doctrees/en \
    docs docs/_build/html

uv run --group docs sphinx-build "$@" -W --keep-going -b html \
    -D language=ja \
    -d docs/_build/doctrees/ja \
    docs docs/_build/html/ja
