#!/usr/bin/env python3
"""Print the dated changelog section for a release."""

import argparse
import re
import sys
from datetime import date
from pathlib import Path


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version")
    parser.add_argument("changelog", type=Path)
    args = parser.parse_args()
    if args.version.casefold() == "unreleased":
        parser.error("Unreleased is not a release version")

    lines = args.changelog.read_text(encoding="utf-8").splitlines()
    heading = f"## [{args.version}]"
    matches = [i for i, line in enumerate(lines) if line.startswith(heading)]
    if not matches:
        parser.error(f"missing changelog heading {heading}")
    if len(matches) > 1:
        parser.error(f"duplicate changelog heading {heading}")

    index = matches[0]
    suffix = lines[index][len(heading) :].rstrip()
    if not re.fullmatch(r" - \d{4}-\d{2}-\d{2}", suffix):
        parser.error(f"expected a dated heading: {heading} - YYYY-MM-DD")
    try:
        date.fromisoformat(suffix[3:])
    except ValueError:
        parser.error(f"invalid date in {lines[index]}")

    body: list[str] = []
    for line in lines[index + 1 :]:
        if line.startswith("## "):
            break
        if line.strip() or body:
            body.append(line)
    while body and not body[-1].strip():
        body.pop()
    if not body:
        parser.error(f"empty changelog section for {args.version}")
    # Write UTF-8 regardless of the console encoding (cp1252 on Windows).
    sys.stdout.buffer.write(("\n".join(body) + "\n").encode("utf-8"))


if __name__ == "__main__":
    _main()
