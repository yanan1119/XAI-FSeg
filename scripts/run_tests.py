"""Run supported regression suites in isolated Python processes."""
from pathlib import Path
import argparse
import os
import subprocess
import sys
ROOT = Path(__file__).resolve().parents[1]
SUITES = {"shared": ("tests", "test_*.py"), "ablation": ("experiments/module_ablation", "test_a2_*.py"), "framework": ("experiments/framework", "test_*.py")}
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suites", nargs="*", metavar="SUITE", help="shared, ablation, framework; defaults to all")
    args = parser.parse_args()
    unknown = set(args.suites) - set(SUITES)
    if unknown: parser.error("unknown suites: " + ", ".join(sorted(unknown)))
    results = []
    for name in args.suites or SUITES:
        folder, pattern = SUITES[name]
        print(f"Running {name}", flush=True)
        result = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", folder, "-p", pattern, "-v"], cwd=ROOT, env={**os.environ, "NO_ALBUMENTATIONS_UPDATE": "1"})
        results.append(result.returncode)
    return int(any(results))
if __name__ == "__main__": raise SystemExit(main())
