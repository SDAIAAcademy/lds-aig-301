"""Write labs/data/reference/*.json by running every lab source with AIG301_CAPTURE=1 (full mode).

Run from labs/ after prepare_data.py:  uv run python _tools/make_reference.py [D1_2_test_to_production ...]
The safety-net cells of the participants' notebooks read these files.
"""
import os
import subprocess
import sys
from pathlib import Path

LABS = Path(__file__).resolve().parents[1]
names = sys.argv[1:] or sorted(p.stem for p in (LABS / "_src").glob("D*.py"))
env = dict(os.environ, AIG301_CAPTURE="1", AIG301_QUICK="0", PYTHONUTF8="1", MPLBACKEND="Agg")
for name in names:
    print("==", name, flush=True)
    r = subprocess.run([sys.executable, str(LABS / "_src" / f"{name}.py")], cwd=LABS, env=env)
    if r.returncode:
        sys.exit(f"failed: {name}")
print("references:", len(list((LABS / "data" / "reference").glob("*.json"))))
