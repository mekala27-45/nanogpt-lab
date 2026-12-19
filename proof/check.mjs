import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { alphabet, encode, unpack, Transformer, distill, generate, verify, seeded,
         benchmark, capacity } from "./runtime.mjs";

const params = JSON.parse(readFileSync(0, "utf8"));
const model = unpack(params.weights);
const draft = distill(model);
const prefix = params.prompt || "ROMEO:";
const scenario = {prompt:prefix, width:3, count:40, seed:42, temperature:0.75};
const net = new Transformer(model);
const rng = seeded(71);
const seq = Array.from({length:capacity}, () => Math.floor(rng() * alphabet.length));
const full = net.forward(seq);
assert.throws(() => net.forward([2]), /overflow/);
assert.throws(() => net.truncate(-1));
assert.throws(() => net.truncate(capacity + 1));
net.truncate(0);
assert.deepEqual(seq.flatMap(id => net.forward([id])), full);
net.truncate(9);
const tail = seq.slice(7, 19);
assert.deepEqual(net.forward(tail), new Transformer(model).forward([...seq.slice(0,9), ...tail]).slice(9));

let comparisons = 0;
const prompts = ["ROMEO:", "KING HENRY:", "To be, or", "O my lord,", "The king",
  "A", "How now?", "The night", "Dear", "Enter", "Is it", "Give me", "What",
  "Wherefore", "Sweet", "Go", "Thou", "I have", "\n", "TOM:"];
for (const prompt of prompts) {
  const request = {...scenario, prompt, temperature:0, width:0, count:24};
  const baseline = generate(model, draft, request);
  for (const width of [1,3,5,8]) {
    const run = generate(model, draft, {...request, width});
    assert.equal(run.text, baseline.text);
    comparisons++;
  }
}

// Replay each round by recomputing its entire committed prefix in a clean cache.
const record = generate(model, draft, scenario);
const repeat = generate(model, draft, scenario);
assert.deepEqual(record.history, repeat.history);
let prior = scenario.prompt;
const seen = new Set();
for (const row of record.history) {
  const chosen = row.kept + row.extra;
  assert.equal(row.before, prior.length - 1);
  assert.equal(row.committed, prior + chosen);
  assert.equal(row.after, row.committed.length - 1);
  assert.equal(row.checkedThrough - row.after, row.discarded);
  assert.equal(row.checks.length, row.kept.length + Number(row.rejected));
  assert.equal(row.rejected, row.discarded > 0);
  seen.add(row.rejected ? (row.kept ? "middle" : "first") : (row.guesses ? "all" : "single"));
  const oracle = new Transformer(model).forward(encode(prior + row.guesses));
  for (const [i, check] of row.checks.entries()) {
    const logits = oracle[prior.length - 1 + i];
    const z = logits.reduce((acc, v) => acc + Math.exp(v / scenario.temperature), 0);
    const prob = Math.exp(logits[check.proposal] / scenario.temperature) / z;
    assert.ok(Math.abs(check.p - prob) < 1e-10);
  }
  prior = row.committed;
}
for (const outcome of ["first","middle","all"]) assert.ok(seen.has(outcome), outcome);
assert.equal(record.counters.scored, record.counters.emitted + record.counters.discarded);

const equal = verify([1,0], [1,0], 0, () => 0.9999);
assert.ok(equal.accepted);
assert.throws(() => verify([1,0], [0,1], 0, rng), /zero-probability/);
assert.equal(verify([0,1], [1,0], 0, () => 0).id, 1);
assert.equal(verify([0.3,0.1,0.6], [0,1,0], 1, () => 0.9).id, 2);
const hits = [0,0,0], p = [0.6,0.3,0.1], q = [0.2,0.5,0.3];
for (let i = 0; i < 100000; i++) {
  const u = rng();
  const out = verify(p, q, u < 0.2 ? 0 : u < 0.7 ? 1 : 2, rng);
  hits[out.id]++;
}
hits.forEach((n,i) => assert.ok(Math.abs(n/100000 - p[i]) < 0.005));
for (const bad of [{prompt:""}, {prompt:"0"}, {seed:-1}, {width:9}, {count:60},
                   {count:0}, {temperature:NaN}]) {
  assert.throws(() => generate(model,draft,{...scenario, ...bad}));
}
const edge = generate(model,draft,{...scenario, prompt:"a".repeat(64), count:1});
assert.equal(edge.text.length, 65);
assert.equal(edge.history[0].guesses.length, 0);
const result = benchmark(model, draft, {...scenario, temperature:0}, 3);
assert.equal(result.pairedText, true);
const response = {alphabet, comparisons, hits, cases:[...seen], sequence:seq,
  greedy:generate(model,draft,{...scenario,temperature:0}).text,
  ...(params.includeLogits ? {logits: full.map(x => [...x])} : {})};
console.log(JSON.stringify(response));
