<div align="center">

# NanoGPT-Lab

**A Llama-style, decoder-only transformer written from the attention layer up: RoPE, RMSNorm, SwiGLU, weight tying and a KV cache. No `nn.Transformer`.**

[![CI](https://github.com/mekala27-45/nanogpt-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/mekala27-45/nanogpt-lab/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.12-ee4c2c.svg)](https://pytorch.org/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

[Live demo on Hugging Face Spaces](https://huggingface.co/spaces/mekalaajayk/nanogpt-lab)

</div>

Each modern component is written by hand and switched by config, so an ablation study can measure what each one is worth. One test checks that KV-cache decoding matches a full forward pass for every architecture variant, which is the bug that usually ships without anyone noticing.

## Inspect speculative decoding in a browser

[First Proof](proof/README.md) runs the trained character model in a browser worker. Step through a draft, inspect a rejected character and see which attention cache entries were discarded. Time direct and speculative decoding on your own device.

```sh
python proof/build.py
```

Open `First-Proof.html` locally. The build uses only the Python standard library and the checked-in checkpoint. The reader needs no server or account.

## What is in it

- **The Llama recipe, from scratch.** Rotary embeddings, RMSNorm and a SwiGLU MLP, each written directly and unit tested. `test_rope.py` checks that RoPE preserves norms and depends only on relative position.
- **A correctness test with teeth.** `test_kv_cache.py` asserts that cached incremental decoding equals a full forward pass to `1e-4`, across all five architecture variants. A wrong RoPE offset or cache mask fails it.
- **A fair ablation.** The same code trains RoPE against learned positions, RMSNorm against LayerNorm and SwiGLU against GELU on identical data and seed, and reports the change in validation loss next to parameter counts.
- **Runs on a laptop.** The default config trains a model of about 1M parameters on CPU. The `full` config scales to a GPU with one flag.
- **Typed, tested, containerized.** mypy, ruff, black, 26 tests and a lean CPU Docker image, all run in CI.

## Architecture

```mermaid
flowchart LR
    T[tokens] --> E[embedding]
    E --> B["N × pre-norm block"]
    B --> F[final RMSNorm]
    F --> H["tied LM head"]
    H --> L[logits]
    subgraph block
      direction TB
      A["x + Attention(Norm x)<br/>RoPE · KV-cache"] --> M["x + SwiGLU(Norm x)"]
    end
```

See **[ARCHITECTURE.md](ARCHITECTURE.md)** for the reasoning behind each choice.

## Results

A **1.06M-parameter** character-level model (4 layers, 4 heads, d=128, block=128,
65-char vocab) trained on Tiny Shakespeare, **on CPU**, for 2,000 iterations
(about 40 minutes of compute). A random guess over a 65-symbol vocab scores **log₂(65) ≈ 6.02 bits/char**.

| | Validation |
|---|---:|
| Cross-entropy loss | **1.506** |
| Bits per character | **2.17** (vs 6.02 random) |
| Perplexity | 4.51 |

### Sample (temperature 0.8)

```text
May the earth of never thing this time field
Metch'd discover'd case, and I will glad by his mother,
and citizens of damnawful thought only they do here?

Nurse:
Well, do you tell thee with his father's love.
Died all my heart way, but one Nepture thee,
From my party begin in judgment remains
That p
```

Speaker cues such as `Nurse:`, dialogue and archaic diction, learned one character
at a time from 1 MB of text by a 1M-parameter model. It is not coherent English at
this size, but the shape of the play is there.

### Ablation: what each modern component is worth

Each variant trained identically (300 iters, same seed/data) on a smaller/faster
model; lower validation loss is better. This is a directional study. The absolute loss
is higher than the headline model because the ablation model is smaller.

| Variant | Val loss | Bits/char | Params | Δ loss vs baseline |
|---|---:|---:|---:|---:|
| **Baseline**: RoPE + RMSNorm + SwiGLU | **2.045** | 2.95 | 449,280 | n/a |
| Learned positions (no RoPE) | 2.354 | 3.40 | 449,280 | **+0.309** |
| LayerNorm (no RMSNorm) | 2.046 | 2.95 | 449,952 | +0.001 |
| GELU MLP (no SwiGLU) | 2.151 | 3.10 | 340,128 | +0.106 |

**What it shows:**
- **RoPE matters most.** Swapping it for learned absolute positions costs **+0.31 loss**, by far the largest gap.
- **RMSNorm matches LayerNorm in quality here** (+0.001, within noise). It uses fewer parameters and less compute, so it is the right default, not an accuracy win.
- **SwiGLU beats GELU by 0.11.** It also carries about 109k more parameters (3 projections against 2), so part of the gain is capacity. The params column shows that.

## Quickstart

Everything also runs in Docker, with no local Python.

```bash
# Train the smoke model on CPU (downloads + verifies data), then sample:
docker build -t nanogpt-lab .
docker run --rm -v "$PWD":/app nanogpt-lab python -m nanogpt_lab.train --config config/smoke.yaml
docker run --rm -v "$PWD":/app nanogpt-lab python -m nanogpt_lab.model.generate --prompt "ROMEO:"
```

With Python 3.12:

```bash
make setup
make train                 # CPU smoke run on Tiny Shakespeare
make generate              # sample from the checkpoint
make ablate                # run the ablation study
make train CONFIG=config/full.yaml   # ~25M params on TinyStories (needs a GPU)
```

### Interactive demo

`app.py` is a Gradio UI (prompt + temperature/top-k) deployable to Hugging Face
Spaces:

```bash
pip install -r requirements-demo.txt
python app.py     # http://localhost:7860
```

## Project layout

```
src/nanogpt_lab/
  config.py            typed config (pydantic)
  data/                char tokenizer + corpus download/split
  model/
    rope.py            rotary embeddings (from scratch)
    layers.py          RMSNorm, SwiGLU, GELU MLP
    attention.py       causal self-attention + KV cache
    transformer.py     the GPT model
    generate.py        sampling + cached incremental decode
  evaluate.py          batching, loss, bits-per-char, perplexity
  train.py             AdamW + cosine LR loop, checkpointing
  ablation.py          the architecture ablation study
tests/                 26 tests incl. KV-cache equivalence & overfit-a-batch
app.py                 Gradio demo (Hugging Face Spaces)
```

## Tech stack

Python 3.12 · PyTorch 2.12 (CPU) · Pydantic v2 · structlog · pytest · Docker · GitHub Actions · Gradio

## Data & license

Tiny Shakespeare (public domain), via Karpathy's char-rnn repo; the loader pins its
SHA-256. TinyStories (Eldan & Li, 2023) for the GPU config. Code under the [MIT License](LICENSE).
