# First Proof

What happens to the work a model does on a draft it ultimately rejects? First Proof runs a small transformer in a browser worker and shows exactly where its attention cache rolls back. The manuscript, corrections and timing measurements come from the embedded checkpoint.

## Open the manuscript

From the repository root, use Python 3.12 to build a single HTML file.

```sh
python proof/build.py
```

Open `First-Proof.html` in a modern browser. The file includes its own weights, worker and interface. The builder refuses to replace an existing file. Pass another path to build a second copy.

1. The first view stops at a correction. Choose **Show draft**, then **Reveal check**. Underlined characters survived. The red stroke shows the first rejected character. The remaining proposals are discarded.
2. Select a checked character to see its draft probability, target probability and acceptance draw. Spaces and line breaks have visible marks. The cache strip distinguishes retained positions from discarded computation.
3. Step with the arrows or drag the round slider. Space reveals the check and R moves to the next rejection when focus is outside a control. The phone layout keeps playback controls at the bottom.
4. Try a longer draft, choose **Set new proof** and then **Time both methods**. Download the trace for per-round evidence and the latest timing samples.

## Why a shorter trace can take longer

One local Node 24.19.0 run on Windows x64 used the opening `ROMEO:`, seed 42, temperature 0.75, and 40 new characters. Each method warmed up once. The table shows median decoding time across seven repetitions per method with alternating execution order. Timings include sampling and trace construction. Prompt prefill and building the draft table are measured separately.

| Draft length | Target rounds | Scored positions | Discarded | Direct | Draft + verify |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 23 | 45 | 5 | 14.11 ms | 14.60 ms |
| 3 | 16 | 63 | 23 | 12.36 ms | 19.86 ms |
| 5 | 19 | 112 | 72 | 12.30 ms | 35.88 ms |
| 8 | 15 | 126 | 86 | 12.95 ms | 42.98 ms |

Direct decoding used 40 rounds and scored 40 positions. At width three, verifying 63 positions took 16 rounds. The typed-array kernels execute serially on one CPU thread. A rejected suffix costs real arithmetic, and reducing the number of forward calls alone does not guarantee lower latency. Browser timing uses five paired repeats. Each platform and prompt can give a different result. Timing a sampled run compares the same output length and settings. The paths can consume different random draws and produce different passages.

## Implementation

- **Target.** The checked-in 300-step checkpoint uses 340,128 unique parameters, three pre-norm layers, four attention heads, width 96, RMSNorm, rotate-half RoPE, GELU and tied embeddings. It differs from the current training defaults. The builder checks the exact checkpoint digest and reads only its ordered float storages from the ZIP container. It never evaluates serialized Python objects. The reader supports this checkpoint on little-endian devices.
- **Draft.** Evaluate each of the 65 vocabulary characters alone once. The resulting transition table predicts from the preceding character only. It is an inexpensive approximation to the target with no extra training. The browser builds it once when the worker starts.
- **Verification.** Following [Leviathan, Kalman and Matias, ICML 2023](https://proceedings.mlr.press/v202/leviathan23a.html), accept a proposal with probability `min(1, p / q)`. Here `p` is the target probability and `q` the draft probability. Accepted mass is `min(p,q)`. A rejection samples the normalized positive part of `p - q`, restoring the missing mass. All proposals accepted yields one extra target character. Temperature zero reduces both distributions to deterministic first-maximum choices.
- **Rollback.** With one pending character and a cache of length L, a single causal block scores the pending character and k proposals. If a proposals survive, retain L + 1 + a positions. The new correction or extra character remains pending. The next write overwrites discarded slots before they can be read. One final character may be emitted from position 64. The runner rejects overlength requests and never silently shifts positions.
- **Scope.** Each token is a character. The model can produce fragments and repetitions. This is a teaching and measurement tool for a fixed small network. It does not predict GPU throughput, evaluate prose quality or load arbitrary checkpoints.

## Reproduce

Use Node 22 or newer and Python 3.12. The first two commands require no third-party Python packages.

```sh
python proof/run.py test
python proof/run.py bench > timing.json
python -m pytest tests/test_proof.py -v
```

The first command checks 80 greedy comparisons across 20 prompts and four draft lengths, 100,000 seeded acceptance trials, full versus cached logits, rejection at the first and middle positions, full acceptance and context bounds. The timing sweep covers 24 combinations. The PyTorch test requires the repository's development dependencies. It checks all 4,160 logits across one complete context with absolute and relative tolerances of 1e-4 and checks 40 greedy characters. The hosted browser test uses the runner's Chrome and ChromeDriver to exercise the built file at desktop and phone widths.
