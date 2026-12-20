// The 300-step checkpoint stores a 3-layer GELU model, not the current training defaults.
export const alphabet = "\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
export const capacity = 64;
const D = 96, H = 24, V = alphabet.length;

export function unpack(base64) {
  const bytes = Uint8Array.from(atob(base64), ch => ch.charCodeAt(0));
  if (new Uint8Array(new Uint32Array([1]).buffer)[0] !== 1) throw Error("Little endian required");
  const weights = new Float32Array(bytes.buffer);
  let offset = 0;
  function take(n) {
    const chunk = weights.subarray(offset, offset + n);
    offset += n;
    return chunk;
  }
  const emb = take(D * V);
  const blocks = Array.from({length: 3}, () => ({
    n1: take(D), qkv: take(D * 3 * D), proj: take(D * D), n2: take(D),
    fc: take(D * 4 * D), b1: take(4 * D), out: take(4 * D * D), b2: take(D)
  }));
  const final = take(D);
  if (offset !== weights.length || !weights.every(Number.isFinite)) throw Error("Invalid weights");
  return {emb, blocks, final, bytes: bytes.length};
}

function dot(w, x, bias) {
  const cols = x.length;
  const y = new Float32Array(w.length / cols);
  for (let i = 0; i < y.length; i++) {
    let s = bias ? bias[i] : 0;
    const start = i * cols;
    for (let j = 0; j < cols; j++) s += w[start + j] * x[j];
    y[i] = s;
  }
  return y;
}

function norm(x, w) {
  let ss = 0;
  for (const a of x) ss += a * a;
  const scale = 1 / Math.sqrt(ss / D + 1e-5);
  return x.map((a, i) => a * scale * w[i]);
}

function add(x, delta) {
  for (let i = 0; i < D; i++) x[i] += delta[i];
}

// GELU via the Abramowitz and Stegun 7.1.26 approximation to erf.
function gelu(x) {
  const z = Math.abs(x) / Math.SQRT2, t = 1 / (1 + 0.3275911 * z);
  const a = ((((1.061405429*t - 1.453152027)*t + 1.421413741)*t - 0.284496736)*t + 0.254829592)*t;
  const tail = 0.5 * a * Math.exp(-z * z);
  return x * (x < 0 ? tail : 1 - tail);
}

const rotations = Array.from({length: capacity}, (_, pos) =>
  Array.from({length: H/2}, (_, i) => {
    const angle = pos / (10000 ** (2*i/H));
    return [Math.cos(angle), Math.sin(angle)];
  }));

function attend(qkv, kv, pos) {
  const q = qkv.subarray(0, D), k = qkv.subarray(D, 2*D);
  for (const x of [q, k]) {
    for (let h = 0; h < D; h += H) {
      for (let i = 0; i < H/2; i++) {
        const [cos, sin] = rotations[pos][i];
        const a = x[h+i], b = x[h+i+H/2];
        x[h+i] = cos*a - sin*b;
        x[h+i+H/2] = sin*a + cos*b;
      }
    }
  }
  kv.k.set(k, pos*D);
  kv.v.set(qkv.subarray(2*D), pos*D);
  const y = new Float32Array(D), scores = new Float64Array(pos+1);
  for (let h = 0; h < D; h += H) {
    let peak = -Infinity;
    for (let j = 0; j <= pos; j++) {
      let s = 0;
      for (let i = 0; i < H; i++) s += q[h+i] * kv.k[j*D+h+i];
      scores[j] = s / Math.sqrt(H);
      peak = Math.max(peak, scores[j]);
    }
    let sum = 0;
    for (let j = 0; j <= pos; j++) sum += scores[j] = Math.exp(scores[j] - peak);
    for (let i = 0; i < H; i++) {
      let s = 0;
      for (let j = 0; j <= pos; j++) s += scores[j] * kv.v[j*D+h+i];
      y[h+i] = s / sum;
    }
  }
  return y;
}

export class Transformer {
  constructor(model) {
    this.weights = model;
    this.kv = model.blocks.map(() => ({
      k: new Float32Array(capacity*D), v: new Float32Array(capacity*D)
    }));
    this.length = 0;
  }
  truncate(n) {
    if (!Number.isInteger(n) || n < 0 || n > this.length) throw Error("Invalid rollback");
    // Stale slots are overwritten before each subsequent causal read.
    this.length = n;
  }
  forward(tokens) {
    if (!tokens.length || tokens.length + this.length > capacity) throw Error("Context overflow");
    if (tokens.some(id => !Number.isInteger(id) || id < 0 || id >= V)) throw Error("Invalid ID");
    const {emb, blocks, final} = this.weights;
    const rows = tokens.map(t => emb.slice(t*D, (t+1)*D));
    // One layer-major causal block. Rows are evaluated serially on a single JS thread.
    for (const [l, w] of blocks.entries()) {
      const projections = rows.map(x => dot(w.qkv, norm(x, w.n1)));
      for (let i = 0; i < rows.length; i++) {
        const x = rows[i];
        add(x, dot(w.proj, attend(projections[i], this.kv[l], this.length+i)));
        const activation = dot(w.fc, norm(x, w.n2), w.b1).map(gelu);
        add(x, dot(w.out, activation, w.b2));
      }
    }
    this.length += tokens.length;
    return rows.map(x => dot(emb, norm(x, final)));
  }
}

// Distill a cheap proposal table from the trained target's 65 single-character prefixes.
export function distill(model) {
  const net = new Transformer(model);
  return Array.from(alphabet, (_, i) => {
    net.truncate(0);
    return net.forward([i])[0];
  });
}

export function distribution(logits, temperature) {
  const peak = Math.max(...logits);
  const p = new Float64Array(logits.length);
  if (temperature === 0) {
    p[logits.indexOf(peak)] = 1;
    return p;
  }
  let sum = 0;
  for (let i = 0; i < p.length; i++) sum += p[i] = Math.exp((logits[i] - peak) / temperature);
  for (let i = 0; i < p.length; i++) p[i] /= sum;
  return p;
}

export function seeded(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6D2B79F5) | 0;
    let x = Math.imul(state ^ (state >>> 15), 1 | state);
    x ^= x + Math.imul(x ^ (x >>> 7), 61 | x);
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
  };
}

function draw(p, random, total = 1) {
  let remaining = random() * total, last = -1;
  for (let i = 0; i < p.length; i++) {
    if (p[i] <= 0) continue;
    last = i;
    remaining -= p[i];
    if (remaining < 0) return i;
  }
  if (last < 0) throw Error("Empty sampling distribution");
  return last;
}

export function verify(p, q, id, random) {
  if (!(q[id] > 0)) throw Error("Draft selected a zero-probability token");
  const alpha = Math.min(1, p[id] / q[id]);
  const u = random();
  if (u < alpha) return {id, accepted: true, alpha, u};
  const diff = Float64Array.from(p, (v, i) => Math.max(0, v - q[i]));
  const sum = diff.reduce((a, b) => a + b, 0);
  if (!(sum > 0)) throw Error("Rejected without a positive residual");
  return {id: draw(diff, random, sum), accepted: false, alpha, u};
}

export function encode(text) {
  const ids = Array.from(text, c => alphabet.indexOf(c));
  if (!ids.length || ids.includes(-1)) throw Error("Use characters from the checkpoint alphabet.");
  return ids;
}
export const decode = ids => ids.map(id => alphabet[id]).join("");

export function generate(model, draft, options) {
  const {prompt, count, width, temperature, seed} = options;
  const ids = encode(prompt);
  if (!Number.isInteger(count) || count < 1 || ids.length + count > capacity + 1)
    throw Error("The prompt and output must fit in 65 characters.");
  if (!Number.isInteger(width) || width < 0 || width > 8) throw Error("Invalid draft width");
  if (!Number.isFinite(temperature) || temperature < 0 || temperature > 2) throw Error("Invalid heat");
  if (!Number.isInteger(seed) || seed < 0 || seed > 4294967295) throw Error("Invalid seed");
  const rng = seeded(seed), target = new Transformer(model);
  const history = [];
  const start = performance.now();
  if (ids.length > 1) target.forward(ids.slice(0, -1));
  const ready = performance.now();
  const table = width ? draft.map(row => distribution(row, temperature)) : [];
  let emitted = 0, accepted = 0, proposals = 0, corrections = 0, scored = 0;
  while (emitted < count) {
    const before = target.length;
    if (before !== ids.length - 1) throw Error("Cache does not match committed prefix");
    const k = Math.min(width, count - emitted - 1);
    const pending = ids.at(-1), block = [pending];
    for (let i = 0; i < k; i++) block.push(draw(table[block[i]], rng));
    const rows = target.forward(block);
    scored += block.length;
    proposals += k;
    const checks = [], kept = [];
    let extra, rejected = false;
    for (let i = 0; i < k; i++) {
      const p = distribution(rows[i], temperature);
      const q = table[block[i]], proposal = block[i+1];
      const v = verify(p, q, proposal, rng);
      checks.push({...v, proposal, p: p[proposal], q: q[proposal]});
      if (!v.accepted) {
        extra = v.id;
        rejected = true;
        corrections++;
        break;
      }
      kept.push(proposal);
    }
    if (!rejected) extra = draw(distribution(rows[k], temperature), rng);
    target.truncate(before + kept.length + 1);
    accepted += kept.length;
    ids.push(...kept, extra);
    emitted += kept.length + 1;
    history.push({
      before, after: target.length, checkedThrough: before + block.length, pending,
      guesses: decode(block.slice(1)), kept: decode(kept), extra: alphabet[extra], rejected,
      checks, committed: decode(ids), discarded: k - kept.length
    });
  }
  const elapsed = performance.now();
  return {
    options: {...options}, text: decode(ids), history,
    counters: {emitted, accepted, proposals, corrections, scored, rounds: history.length,
      discarded: proposals - accepted, prefillPositions: prompt.length - 1},
    ms: {prefill: ready - start, decode: elapsed - ready}
  };
}

export function benchmark(model, draft, options, repeats = 5) {
  if (!Number.isInteger(repeats) || repeats < 1 || repeats % 2 === 0) throw Error("Use odd repeats");
  const baseline = {...options, width: 0};
  generate(model, draft, baseline);
  generate(model, draft, options);
  const runs = [[], []];
  for (let i = 0; i < repeats; i++) {
    for (const path of (i % 2 ? [1, 0] : [0, 1])) {
      runs[path].push(generate(model, draft, path ? options : baseline));
    }
  }
  const median = a => [...a].sort((a,b) => a-b)[Math.floor(a.length/2)];
  const summarize = group => {
    const samples = group.map(r => r.ms.decode);
    const ms = median(samples);
    return {decodeMs:ms, prefillMs:median(group.map(r => r.ms.prefill)), samples,
      tokensPerSecond:ms > 0 ? options.count*1000/ms : null, ...group[0].counters};
  };
  const pairedText = runs[0].every((r,i) => r.text === runs[1][i].text);
  if (!options.temperature && !pairedText) throw Error("Greedy parity check failed");
  const direct = summarize(runs[0]), speculative = summarize(runs[1]);
  return {options, repeats, direct, speculative, pairedText,
    speedRatio: speculative.decodeMs > 0 ? direct.decodeMs / speculative.decodeMs : null};
}
