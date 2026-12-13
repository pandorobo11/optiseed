#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

# Build the English manual into docs/_build/html and the Japanese manual into
# docs/_build/html/ja. Separate doctree directories keep incremental caches
# from colliding and keep .doctrees out of the HTML output. Any extra arguments
# (such as -E -a) are forwarded to both sphinx-build invocations.
uv run --group docs sphinx-build "$@" -W --keep-going -b html \
    -d docs/_build/doctrees/en \
    docs docs/_build/html

uv run --group docs sphinx-build "$@" -W --keep-going -b html \
    -D language=ja \
    -d docs/_build/doctrees/ja \
    docs docs/_build/html/ja
