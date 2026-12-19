import {readFileSync} from "node:fs";
import {platform, arch} from "node:os";
import {unpack, distill, benchmark} from "./runtime.mjs";

const {weights} = JSON.parse(readFileSync(0, "utf8"));
const model = unpack(weights);
const start = performance.now();
const draft = distill(model);
const setupMs = performance.now() - start;
const rows = [];
for (const prompt of ["ROMEO:", "O my lord,", "The king"]) {
  for (const temperature of [0, 0.75]) {
    for (const width of [1,3,5,8]) {
      const result = benchmark(model, draft, {prompt, temperature, width, seed:42, count:40}, 7);
      rows.push(result);
    }
  }
}
console.log(JSON.stringify({node:process.version, platform:platform(), arch:arch(),
  clock:"performance.now, milliseconds", setupMs, modelBytes:model.bytes,
  method:"One warm-up per path. Interleaved order. Seven paired repeats per setting. Decode includes trace creation, probability conversion and cache rollback. Prompt prefill and one-time draft creation are separate. Sampling paths may emit different text.",
  rows}, null, 2));
