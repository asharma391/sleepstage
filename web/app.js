import { spectrogram, normalise, EPOCH } from "./features.js";
import { readEdf } from "./edf.js";

const STAGES = ["Wake", "N1", "N2", "N3", "REM"];
const ROW = [0, 2, 3, 4, 1]; // chart rows, top to bottom: Wake, REM, N1, N2, N3
const $ = (id) => document.getElementById(id);
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v);
let session, night, view, cursor = 0;

const setStatus = (text, error = false) => { $("status").textContent = text; $("status").classList.toggle("error", error); };
const clock = (e) => `${Math.floor(e / 120)} h ${String(Math.floor((e % 120) / 2)).padStart(2, "0")} min`;
const pct = (v) => `${(100 * v).toFixed(1)}%`;

async function stage(signal, truth) {
  const n = Math.floor(signal.length / EPOCH);
  if (n < 20) throw new Error("This recording is under 10 minutes. The model needs a longer one.");
  setStatus(`Reading ${n.toLocaleString()} epochs of EEG…`);
  await new Promise((r) => setTimeout(r, 30));
  const t0 = performance.now();
  const x = normalise(spectrogram(signal));
  const { logits } = await session.run({ x: new ort.Tensor("float32", x, [1, n, 29, 60]) });
  const probs = [], pred = [];
  for (let e = 0; e < n; e++) {
    const l = Array.from(logits.data.slice(e * 5, e * 5 + 5)), m = Math.max(...l), ex = l.map((v) => Math.exp(v - m)), s = ex.reduce((a, b) => a + b);
    probs.push(ex.map((v) => v / s));
    pred.push(l.indexOf(m));
  }
  view = { signal, truth, probs, pred, n };
  setStatus(`Staged ${(n / 120).toFixed(1)} hours of EEG in ${((performance.now() - t0) / 1000).toFixed(1)} s on this device.`);
  cursor = Math.floor(n / 2);
  draw(); summarise(); select(cursor);
}

const path = (y, X, Y) => y.map((s, i) => `${i ? "L" : "M"}${X(i).toFixed(1)} ${Y(s)}L${X(i + 1).toFixed(1)} ${Y(s)}`).join("");

function draw() {
  const box = $("chart"), W = box.clientWidth, H = box.clientHeight, L = 48, B = 24, n = view.n;
  const X = (e) => L + ((W - L - 6) * e) / n, Y = (s) => 14 + ((H - B - 28) * ROW[s]) / 4;
  view.X = X; view.L = L; view.W = W;
  let g = STAGES.map((s, i) => `<text x="0" y="${Y(i) + 5}" fill="${css("--dim")}" font-size="13">${s}</text><line x1="${L}" x2="${W}" y1="${Y(i)}" y2="${Y(i)}" stroke="${css("--line")}"/>`).join("");
  const every = W < 560 ? 2 : 1;
  for (let h = 0; h * 120 <= n; h += every) g += `<text x="${X(h * 120)}" y="${H - 4}" fill="${css("--dim")}" font-size="12" text-anchor="${h ? "middle" : "start"}">${h} h</text>`;
  if (view.truth) g += `<path d="${path(view.truth, X, (s) => Y(s) + 4)}" fill="none" stroke="${css("--tech")}" stroke-width="1.5"/>`;
  g += `<path d="${path(view.pred, X, Y)}" fill="none" stroke="${css("--lamp")}" stroke-width="2"/>`;
  g += `<line id="cursor" y1="4" y2="${H - B}" stroke="${css("--text")}"/>`;
  box.innerHTML = `<svg viewBox="0 0 ${W} ${H}">${g}</svg>`;
  $("legend").innerHTML = `<span><i style="color:${css("--lamp")}"></i>Model</span>` + (view.truth ? `<span><i style="color:${css("--tech")}"></i>Sleep technician</span>` : "") + `<span>Drag or use the arrow keys to look at any 30 seconds.</span>`;
}

function select(e) {
  cursor = Math.min(view.n - 1, Math.max(0, e));
  const x = view.X(cursor + 0.5), line = $("cursor");
  line.setAttribute("x1", x); line.setAttribute("x2", x);
  const said = STAGES[view.pred[cursor]];
  $("when").textContent = `${clock(cursor)} in: ${said}` + (view.truth ? `, technician scored ${STAGES[view.truth[cursor]]}` : "");
  $("probs").innerHTML = STAGES.map((s, i) => `<dt>${s}</dt><dd class="track"><b style="width:${100 * view.probs[cursor][i]}%"></b></dd><dd class="pct">${Math.round(100 * view.probs[cursor][i])}%</dd>`).join("");
  const c = $("wave"), r = devicePixelRatio || 1, w = c.clientWidth, h = 120;
  c.width = w * r; c.height = h * r;
  const g = c.getContext("2d"); g.scale(r, r); g.strokeStyle = css("--text"); g.lineWidth = 1; g.beginPath();
  for (let i = 0; i < EPOCH; i++) {
    const v = Math.max(-100, Math.min(100, view.signal[cursor * EPOCH + i]));
    g[i ? "lineTo" : "moveTo"]((w * i) / EPOCH, h / 2 - (v * h) / 210);
  }
  g.stroke();
}

function summarise() {
  const { pred, truth, n } = view, asleep = pred.filter((s) => s).length;
  const first = pred.findIndex((s) => s), items = [["Time asleep", clock(asleep)]];
  if (first >= 0) items.push(["Deep sleep (N3)", clock(pred.filter((s) => s === 3).length)], ["REM", clock(pred.filter((s) => s === 4).length)]);
  if (truth) items.push(["Matches the technician", pct(pred.filter((s, i) => s === truth[i]).length / n)]);
  $("summary").innerHTML = items.map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("");
}

function results(r) {
  $("score").textContent = `Tested on ${r.nights} nights from ${r.people} people, in five rounds where the test people were never in the training set. It agrees with the sleep technician on ${pct(r.accuracy)} of ${r.epochs.toLocaleString()} epochs (macro-F1 ${r.macro_f1.toFixed(3)}, Cohen's kappa ${r.kappa.toFixed(3)}). N1, the brief drift into sleep, is the hardest stage.`;
  const f = Object.values(r.f1);
  $("f1").insertAdjacentHTML("beforeend", `<tr>${STAGES.map((s) => `<th scope="col">${s}</th>`).join("")}</tr><tr>${f.map((v) => `<td>${v.toFixed(2)}</td>`).join("")}</tr>`);
}

async function runSample() {
  $("night").textContent = "Sample night";
  if (!night.signal) {
    setStatus(`Loading the sample night (${((night.epochs * EPOCH * 2) / 1e6).toFixed(0)} MB)…`);
    const b = await fetch("night.bin");
    if (!b.ok) throw new Error("The sample night didn't load. Check your connection and try again.");
    night.signal = Float32Array.from(new Int16Array(await b.arrayBuffer()), (v) => v / 10);
  }
  await stage(night.signal, night.stages);
}

const guard = (fn) => async (...a) => {
  $("sample").disabled = true;
  try { await fn(...a); } catch (e) { setStatus(e.message, true); }
  $("sample").disabled = !session;
};

$("sample").onclick = guard(runSample);
$("file").onchange = guard(async (ev) => {
  const f = ev.target.files[0];
  if (!f) return;
  if (!session) throw new Error("The model hasn't loaded yet. Try again in a moment.");
  setStatus(`Opening ${f.name}…`);
  const { data } = readEdf(await f.arrayBuffer());
  $("night").textContent = f.name;
  ev.target.value = "";
  await stage(data, null);
});
const chart = $("chart");
const at = (ev) => view && select(Math.floor(((ev.clientX - chart.getBoundingClientRect().left - view.L) / (view.W - view.L - 6)) * view.n));
chart.onpointerdown = (ev) => { chart.setPointerCapture(ev.pointerId); at(ev); };
chart.onpointermove = (ev) => ev.buttons && at(ev);
chart.onkeydown = (ev) => {
  const d = { ArrowLeft: -1, ArrowRight: 1 }[ev.key];
  if (d && view) { ev.preventDefault(); select(cursor + d * (ev.shiftKey ? 20 : 1)); }
};
addEventListener("resize", () => { if (view) { draw(); select(cursor); } });

guard(async () => {
  if (!globalThis.ort) throw new Error("The model runtime didn't load. Check your connection and reload.");
  ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
  ort.env.wasm.numThreads = 1;
  const meta = await fetch("night.json");
  if (!meta.ok) throw new Error("The sample night didn't load. Reload to try again.");
  night = await meta.json();
  results(night.results);
  session = await ort.InferenceSession.create("model.onnx");
  await runSample();
})();
