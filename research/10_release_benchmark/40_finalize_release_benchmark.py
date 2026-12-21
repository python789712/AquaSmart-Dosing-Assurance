# -*- coding: utf-8 -*-
"""One-command deterministic rebuild of the release-benchmark deliverables.

The command rebuilds the 420 frozen cases from the released matrix, regenerates
the implementation-independent protocol labels, merges all stored generation
runs, scores final operator-facing text, and writes Table 7 data, the policy comparison,
case/repeat-level results, and a SHA-256 manifest. It performs no API calls.
"""

import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
STEPS = [
    "33_build_release_cases.py",
    "38_build_independent_oracle.py",
    "41_apply_release_gate.py",
    "42_revalidate_statement_policy.py",
    "45_suppression_rootcause_and_tolerance.py",
    "46_explicit_transform_policy.py",
    "47_typed_tuple_field_ablation.py",
    "39_score_independent_oracle.py",
]

# The rebuild is offline but not dependency-free: case construction needs numpy
# and pandas, and the policy comparison needs Pillow and reportlab. All four are pinned in
# requirements.txt. Checking them here means an incomplete environment stops
# before any file in the folder is overwritten.
REQUIRED_MODULES = ("numpy", "pandas", "PIL", "reportlab")


def check_dependencies():
    import importlib

    missing = []
    for name in REQUIRED_MODULES:
        try:
            importlib.import_module(name)
        except ImportError:
            missing.append(name)
    if missing:
        raise SystemExit(
            "Missing required module(s): "
            + ", ".join(missing)
            + ".\nInstall the pinned environment first:  "
            + "pip install -r requirements.txt"
        )


def main():
    check_dependencies()
    for script in STEPS:
        print(f"==> {script}")
        subprocess.run([sys.executable, str(HERE / script)], cwd=HERE, check=True)
    print("Release benchmark finalized. See benchmark_summary.json and artifact_manifest.csv.")


if __name__ == "__main__":
    main()
