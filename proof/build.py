"""Build the one-file reader from the exact repository checkpoint. No pickle execution."""

import base64
import hashlib
import json
from pathlib import Path
import sys
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXPECTED = "aebe187dd1a4d014be774c4ac0f351ca538e4713437a8c8fcb7c76ff5f0b8ac7"


def extract(path):
    # The storage order and architecture are specific to this checked-in training run.
    if hashlib.sha256(path.read_bytes()).hexdigest() != EXPECTED:
        raise ValueError("Checkpoint changed. Verify its tensor layout and tokenizer before exporting.")
    with zipfile.ZipFile(path) as z:
        if z.read("best/byteorder") != b"little":
            raise ValueError("Expected little-endian weights")
        expected = [65 * 96] + [96, 288 * 96, 96 * 96, 96, 384 * 96, 384, 96 * 384, 96] * 3 + [96]
        raw = [z.read("best/data/" + str(i)) for i in range(len(expected))]
        if any(len(buf) != 4 * n for buf, n in zip(raw, expected, strict=True)):
            raise ValueError("Weight storage length mismatch")
        return base64.b64encode(b"".join(raw)).decode("ascii")


def build(dest):
    payload = extract(ROOT / "checkpoints" / "best.pt")
    code = (HERE / "runtime.mjs").read_text(encoding="utf-8")
    worker = code + "\n" + (HERE / "worker.js").read_text(encoding="utf-8")
    template = (HERE / "proof.html").read_text(encoding="utf-8")
    page = template.replace("__WEIGHTS__", payload)
    # Worker lives in a classic blob script, so its module exports stay in the Node entry only.
    worker = worker.replace("\nexport ", "\n")
    page = page.replace("__PROGRAM__", json.dumps(worker).replace("<", "\\u003c"))
    page = page.replace("__INTERFACE__", (HERE / "interface.js").read_text(encoding="utf-8"))
    with dest.open("x", encoding="utf-8", newline="\n") as f:
        f.write(page)


if __name__ == "__main__":
    output = Path(sys.argv[1]) if len(sys.argv) == 2 else Path("First-Proof.html")
    build(output)
    print(output)
