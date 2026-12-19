"""Run the portable engine tests or the median timing sweep with a local Node runtime."""
import json
from pathlib import Path
import subprocess
import sys

from build import extract, ROOT

if __name__ == "__main__":
    modes = {"test": "check.mjs", "bench": "bench.mjs"}
    mode = sys.argv[1] if len(sys.argv) > 1 else "test"
    script = Path(__file__).with_name(modes[mode])
    data = {"weights": extract(ROOT / "checkpoints" / "best.pt")}
    subprocess.run(["node", str(script)], input=json.dumps(data), text=True, check=True)
