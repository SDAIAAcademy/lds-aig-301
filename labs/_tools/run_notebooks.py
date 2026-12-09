"""Execute lab notebooks top to bottom, as a participant would, and report which ones fail.

    uv run python _tools/run_notebooks.py                 # every participant and solution notebook
    uv run python _tools/run_notebooks.py D1_             # only names that start with D1_
    uv run python _tools/run_notebooks.py --full D1_      # full mode (2,000 bootstrap draws)

Quick mode (AIG301_QUICK=1) is the default. The participants' notebooks must run without an error
even with every exercise left blank: each check falls back to data/reference/. Nothing is written
back to the notebooks; outputs go to labs/out/, which is not committed.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

LABS = Path(__file__).resolve().parents[1]


def run(path: Path) -> tuple[bool, str]:
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(LABS)}})
    try:
        client.execute()
        return True, ""
    except Exception as exc:  # report the first failing cell, without absolute paths
        text = str(exc).replace(str(LABS), "labs")
        return False, text.strip().splitlines()[-1][:300]


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--full" not in sys.argv:
        os.environ["AIG301_QUICK"] = "1"
    prefix = args[0] if args else ""
    paths = sorted(LABS.glob(f"{prefix}*.ipynb")) + sorted((LABS / "solutions").glob(f"{prefix}*.ipynb"))
    failed = 0
    for p in paths:
        t = time.time()
        ok, msg = run(p)
        failed += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {p.relative_to(LABS).as_posix():48} {time.time() - t:6.1f}s {msg}")
    print(f"{len(paths) - failed}/{len(paths)} notebooks ran")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
