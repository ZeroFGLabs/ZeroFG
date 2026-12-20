#!/usr/bin/env python3

"""Report all missing or stale prebuilt shader headers in one build."""

import sys
from pathlib import Path


def main(directory, *generated):
    failed = False
    for header in map(Path, generated):
        shipped = Path(directory) / header.name
        if not shipped.is_file() or shipped.read_bytes() != header.read_bytes():
            print(f"Missing or different shader: {shipped}", file=sys.stderr)
            failed = True
    if failed:
        print("Check shader tool versions and options in README.md before "
              "running zerofg_update_prebuilt_shaders.", file=sys.stderr)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
