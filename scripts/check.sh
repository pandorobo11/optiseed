#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

check_only=false
for argument in "$@"; do
    case "$argument" in
        --check-only) check_only=true ;;
        *)
            echo "usage: scripts/check.sh [--check-only]" >&2
            exit 2
            ;;
    esac
done

if [[ "$check_only" == true ]]; then
    FORMAT_COMMAND=(uv run ruff format --check .)
else
    FORMAT_COMMAND=(uv run ruff format .)
fi

# Every later `uv run` must use the lock as-is, even if the sync step failed.
export UV_LOCKED=1

status=0

run_step() {
    local label="$1"
    shift
    printf '\n==> %s\n' "$label"
    if "$@"; then
        return 0
    fi
    status=1
    printf 'FAILED: %s\n' "$label" >&2
}

run_step "Sync locked dependencies" uv sync --all-groups --all-extras --locked
run_step "Format Python files" "${FORMAT_COMMAND[@]}"
run_step "Ruff lint" uv run ruff check .
run_step "Verify formatting" uv run ruff format --check .
run_step "Mypy" uv run mypy
run_step "Normal test suite and coverage gates" bash scripts/check-coverage.sh
run_step "Check documentation translations" uv run python scripts/check-translations.py
run_step "Build HTML documentation" bash scripts/build-docs.sh -E -a
run_step "Run documentation doctests" \
    uv run sphinx-build -E -a -W --keep-going -b doctest docs docs/_build/doctest
run_step "Verify lock file" uv lock --check

exit "$status"
