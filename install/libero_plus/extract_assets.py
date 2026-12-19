#!/usr/bin/env python3
"""Unpack LIBERO-Plus's assets.zip into <checkout>/libero/libero/assets.

The archive stores every file under a long folder prefix that ends in ``LIBERO-plus-0/assets/``;
that prefix is dropped, so ``.../LIBERO-plus-0/assets/scenes/x.xml`` becomes
``<dest>/scenes/x.xml``. About 457,000 files, 9.5 GB unpacked. Entries that would land outside
<dest> are refused.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
import zipfile
from pathlib import Path

MARK = "LIBERO-plus-0/assets/"


def target_of(name: str) -> str | None:
    if MARK in name:
        rel = name.split(MARK, 1)[1]
    elif name.startswith("assets/"):
        rel = name[len("assets/"):]
    else:
        return None
    parts = [p for p in rel.split("/") if p]
    if not parts or any(p in (".", "..") for p in parts) or rel.startswith("/"):
        return None
    return "/".join(parts)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("zip_path", type=Path)
    ap.add_argument("dest", type=Path, help="the assets folder to fill (<checkout>/libero/libero/assets)")
    a = ap.parse_args(argv)
    dest = a.dest.expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)
    t0, n, skipped = time.time(), 0, 0
    with zipfile.ZipFile(a.zip_path) as zf:
        infos = zf.infolist()
        for info in infos:
            if info.is_dir():
                continue
            rel = target_of(info.filename)
            if rel is None:
                skipped += 1
                continue
            out = (dest / rel).resolve()
            if dest not in out.parents:
                skipped += 1
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            n += 1
            if n % 50000 == 0:
                print(f"  {n} files ({time.time() - t0:.0f} s)", flush=True)
    print(f"extracted {n} files into {dest} in {time.time() - t0:.0f} s; skipped {skipped} entries")
    if not (dest / "scenes").is_dir() or not (dest / "new_objects").is_dir():
        print("assets look incomplete (no scenes/ or new_objects/)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
