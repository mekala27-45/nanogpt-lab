"""Numerical parity between the portable reader and the trained PyTorch checkpoint."""

import json
import os
import runpy
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from nanogpt_lab.config import ModelCfg
from nanogpt_lab.model.transformer import GPT

ROOT = Path(__file__).resolve().parents[1]


def test_first_proof_matches_the_trained_model() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is required for the portable reader")
    checkpoint = ROOT / "checkpoints" / "best.pt"
    export = runpy.run_path(str(ROOT / "proof" / "build.py"))
    payload = {"weights": export["extract"](checkpoint), "includeLogits": True}
    proc = subprocess.run(
        [node, str(ROOT / "proof" / "check.mjs")],
        check=True,
        input=json.dumps(payload),
        text=True,
        stdout=subprocess.PIPE,
        timeout=90,
    )
    result = json.loads(proc.stdout)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    chars = state["tokenizer"]["chars"]
    assert "".join(chars) == result["alphabet"]
    cfg = ModelCfg.model_validate(state["config"]["model"])
    model = GPT(cfg, len(chars)).eval()
    model.load_state_dict(state["model"])
    ids = torch.tensor([result["sequence"]])
    with torch.inference_mode():
        logits, _ = model(ids)
        torch.testing.assert_close(torch.tensor(result["logits"]), logits[0], rtol=1e-4, atol=1e-4)
        text = "ROMEO:"
        for _ in range(40):
            tokens = torch.tensor([[chars.index(c) for c in text]])
            out, _ = model(tokens)
            text += chars[int(out[0, -1].argmax())]
    assert text == result["greedy"]
    assert result["comparisons"] == 80


@pytest.mark.skipif(os.getenv("GITHUB_ACTIONS") != "true", reason="Hosted Chrome smoke test")
def test_portable_browser(tmp_path: Path) -> None:
    import sys

    subprocess.run(
        [sys.executable, str(ROOT / "proof" / "browser_check.py"), str(tmp_path / "proof.html")],
        check=True,
        timeout=120,
    )
