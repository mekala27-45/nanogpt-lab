"use strict";
const el = id => document.getElementById(id);
const text = (id, s) => { el(id).textContent = s; };
const glyph = ch => ch === " " ? "·" : ch === "\n" ? "↵" : ch;
const named = ch => ch === " " ? "a space" : ch === "\n" ? "a line break" : "“" + ch + "”";
const pct = n => (n * 100).toFixed(1) + "%";
let trace, timing, setup, index = 0, focus = 0, revealed = true;
let timer = null, busy = false;
const url = URL.createObjectURL(new Blob([program], {type:"text/javascript"}));
const worker = new Worker(url);
URL.revokeObjectURL(url);
const node = (tag, value, cls) => {
  const item = document.createElement(tag);
  item.textContent = value;
  item.className = cls || "";
  return item;
};
const options = () => ({
  prompt: el("prompt").value, width: +el("width").value, temperature: +el("temperature").value,
  count: el("count").valueAsNumber, seed: el("seed").valueAsNumber
});
function note() {
  const row = trace.history[index], v = revealed && row.checks[focus];
  el("probs").hidden = !v;
  for (const [i, b] of [...el("glyphs").querySelectorAll("button")].entries())
    b.setAttribute("aria-pressed", String(i === focus));
  if (!revealed) {
    text("annotation", "In pencil");
    text("finding", row.guesses ? "The draft reads the last character and predicts what comes next. Reveal the check to compare it with the full model." : "One character remains. The target will choose it directly.");
    text("math", "");
  } else if (v) {
    const choice = named(row.guesses[focus]);
    text("annotation", v.accepted ? "Kept in ink" : "A correction");
    text("finding", v.accepted ? "The model kept " + choice + ". Select a different mark to inspect its probability." :
      "The model rejected " + choice + " and inserted " + named(row.extra) + ". The rest of this draft was cut.");
    for (const k of ["q","p"]) {
      text(k, pct(v[k]));
      el(k + "bar").style.width = pct(v[k]);
    }
    text("math", trace.options.temperature === 0 ?
      "Greedy choice · " + (v.accepted ? "same winner" : "different winners") :
      "Keep chance " + pct(v.alpha) + " · draw " + pct(v.u) +
      (v.accepted ? " < " : " ≥ ") + pct(v.alpha));
  } else {
    text("annotation", "Last letter");
    text("finding", "The target adds " + named(row.extra) + " directly to finish the passage.");
    text("math", "");
  }
  const n = revealed ? row.after : row.before;
  el("slots").replaceChildren(...Array.from({length:64}, (_,i) =>
    node("i", "", i < n ? "kept" : revealed && i < row.checkedThrough ? "drop" : "")));
  text("cost", n + " of 64 positions retained.");
  text("discard", revealed ? row.discarded + " discarded this round. " +
    (index + 1 === trace.history.length ? "The passage is complete." : "The last letter waits for the next round.") :
    "The target has not checked this draft yet.");
}
function render() {
  const h = trace.history, row = h[index], prefix = index ? h[index-1].committed : trace.options.prompt;
  const page = el("manuscript");
  page.replaceChildren(node("span", trace.options.prompt, "initial"),
    document.createTextNode(prefix.slice(trace.options.prompt.length)));
  if (revealed) {
    page.append(node("span", row.kept, "ink"), node("span", row.extra, "edit"));
  } else page.append(node("span", row.guesses, "pending"));
  page.append(node("span", "", "cursor"));
  text("round", String(index + 1).padStart(2,"0") + " / " + h.length);
  text("roundLabel", !revealed ? "Pencil draft" : row.rejected ? "Draft & correction" :
    row.guesses ? "Accepted & extended" : "Final character");
  text("toggle", revealed ? "Show draft" : "Reveal check");
  const tray = el("glyphs");
  tray.replaceChildren();
  focus = Math.max(0, row.checks.length - 1);
  [...row.guesses].forEach((char, i) => {
    const check = row.checks[i];
    const isButton = revealed && check;
    const mark = !revealed ? "" : !check ? "unused" : check.accepted ? "accept" : "reject";
    const item = node(isButton ? "button" : "span", glyph(char), mark + (isButton ? "" : " symbol"));
    if (isButton) {
      item.setAttribute("aria-label", "Position " + (i+1) + ", " + named(char) +
        (check.accepted ? ", accepted" : ", rejected"));
      item.onclick = () => { stop(); focus = i; note(); text("live", el("finding").textContent); };
    } else if (revealed) item.title = "Unchecked after rejection";
    tray.append(item);
  });
  if (revealed) {
    tray.append(node("span", row.rejected ? "→" : "+", "symbol"), node("span", glyph(row.extra), "symbol result"));
  } else if (!row.guesses) tray.append(node("em", "No draft needed"));
  el("scrub").max = h.length;
  el("scrub").value = index + 1;
  el("prev").disabled = index === 0;
  el("next").disabled = index === h.length - 1;
  el("mistake").disabled = !h.some(r => r.rejected);
  note();
  const c = trace.counters;
  text("summary", "Full run · " + c.emitted + " characters in " + c.rounds + " rounds · " +
    c.accepted + " of " + c.proposals + " drafts kept");
  text("live", "Round " + (index+1) + ". " + (revealed ? row.kept.length + " accepted. " +
    (row.rejected ? "Correction " : "Target adds ") + named(row.extra) : "Proposed " + row.guesses));
}
function stop() {
  clearInterval(timer);
  timer = null;
  text("play", "▶ Replay");
}
function go(i, show = true) {
  if (!trace) return;
  stop();
  index = Math.min(trace.history.length - 1, Math.max(0, i));
  revealed = show;
  render();
}
el("prev").onclick = () => go(index - 1);
el("next").onclick = () => go(index + 1);
el("toggle").onclick = () => go(index, !revealed);
el("restart").onclick = () => go(0, false);
el("scrub").oninput = e => go(+e.target.value - 1);
el("mistake").onclick = () => {
  if (!trace) return;
  for (let i = 1; i <= trace.history.length; i++) {
    const j = (index + i) % trace.history.length;
    if (trace.history[j].rejected) {go(j); return;}
  }
};
el("play").onclick = () => {
  if (!trace) return;
  if (timer) {stop(); return;}
  if (index === trace.history.length - 1 && revealed) index = 0;
  revealed = false;
  render();
  text("play", "Ⅱ Pause");
  timer = setInterval(() => {
    if (revealed) index++;
    revealed = !revealed;
    render();
    if (revealed && index === trace.history.length-1) stop();
  }, 950);
};
document.addEventListener("keydown", e => {
  if (!trace || e.altKey || e.ctrlKey || e.metaKey || el("bench").open ||
      e.target.closest("input,select,textarea,button,summary,a")) return;
  const keys = {"ArrowLeft":"prev","ArrowRight":"next"," ":"toggle","r":"mistake","R":"mistake"};
  if (keys[e.key]) { e.preventDefault(); el(keys[e.key]).click(); }
});
function lock(flag) {
  busy = flag;
  for (const id of ["measure","run","rerun","save"]) el(id).disabled = flag || (id !== "run" && !trace);
}
function benchmarkTable() {
  const {direct:a, speculative:b, speedRatio:s} = timing;
  text("timing", !s ? "Timer resolution is too low." :
    "Draft + verify took " + (1/s).toFixed(2) + "× the direct decoding time on this device.");
  el("numbers").hidden = false;
  el("rows").replaceChildren();
  for (const [label, key, suffix] of [
    ["Characters emitted","emitted",""], ["Target rounds","rounds",""], ["Positions scored","scored",""],
    ["Discarded positions","discarded",""], ["Prompt prefill","prefillMs"," ms"],
    ["Median decode","decodeMs"," ms"], ["Characters / sec","tokensPerSecond"," /s"]]) {
    const tr = node("tr","");
    tr.append(node("td",label));
    for (const side of [a,b]) tr.append(node("td",side[key] == null ? "–" :
      (suffix ? side[key].toFixed(2) : side[key]) + suffix));
    el("rows").append(tr);
  }
  text("parity", timing.options.temperature ? "Sampling can use different random draws. Equal output length does not require identical text." :
    "Greedy decoding produced identical text in both paths.");
  text("method", "Five timed runs per method, alternating order after a warm-up. Includes the trace and discarded work. The one-time draft table took " + setup.distill.toFixed(1) + " ms and is excluded. This browser scores rows serially, so fewer rounds can still take longer.");
}
function measure() {
  if (busy || !trace) return;
  stop(); lock(true);
  el("numbers").hidden = true;
  text("timing", "Timing the displayed passage…");
  text("parity",""); text("method","");
  if (!el("bench").open) el("bench").showModal();
  worker.postMessage({measure:true, options:trace.options});
}
el("measure").onclick = el("rerun").onclick = measure;
el("close").onclick = () => el("bench").close();
el("save").onclick = () => {
  const data = {format:"first-proof-v1", setup, trace, timing};
  const file = URL.createObjectURL(new Blob([JSON.stringify(data,null,2)], {type:"application/json"}));
  const a = node("a", "");
  a.href = file; a.download = "first-proof-trace.json"; a.click();
  setTimeout(() => URL.revokeObjectURL(file), 1500);
};
el("settings").oninput = () => {
  text("widthVal", el("width").value);
  text("hint","Set new proof to apply these changes. Timing uses the displayed passage.");
  text("error","");
};
el("settings").onsubmit = e => {
  e.preventDefault();
  if (busy) return;
  stop(); lock(true); text("error", "");
  worker.postMessage({options: options(), measure:false});
};
function failure(message) {
  lock(false);
  text("error", message);
  if (el("bench").open) text("timing", message);
}
worker.onerror = event => failure("The inference worker failed. " + event.message);
worker.onmessage = e => {
  const msg = e.data;
  if (msg.error) {failure(msg.error);return;}
  setup = msg.setup;
  if (msg.measure) {
    timing = msg.value; benchmarkTable();
  } else {
    const opening = !trace;
    trace = msg.value; timing = null;
    text("hint","Only the displayed settings were used. Every character counts as one token.");
    const at = opening ? trace.history.findIndex((r,i) => i >= 4 && r.rejected && r.kept.length > 0) : 0;
    go(Math.max(0,at));
    if (!opening && matchMedia("(max-width:680px)").matches) el("manuscript").scrollIntoView({block:"center"});
  }
  lock(false);
};
lock(true);
worker.postMessage({weights, options:options(), measure:false});
