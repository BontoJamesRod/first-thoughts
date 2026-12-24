import "./style.css";
import type { Transformer } from "./model";
import { INPUT, TASKS, type Task } from "./tasks";
import { STEPS, attentionFor, newModel, solve } from "./train";
import type { Moment } from "./worker";

const $ = <T extends Element = HTMLElement>(id: string) => document.getElementById(id) as unknown as T;
const NS = "http://www.w3.org/2000/svg";
function el(name: string, attrs: Record<string, string | number>, text?: string) {
  const e = document.createElementNS(NS, name);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, String(v));
  if (text !== undefined) e.textContent = text;
  return e;
}

let task: Task, model: Transformer, moments: Moment[] = [], shown = 0, layer = 0, seed = 1;
let worker: Worker | null = null, state: "new" | "running" | "paused" | "done" = "new";
let digits = [4, 0, 2, 9, 1, 7], picked = -1;

const slider = $<HTMLInputElement>("when"), go = $("go"), mind = $<SVGSVGElement>("mind");
const W = 760, H = 330, TOP = 34, LOW = 236, GAP = 92;
const column = (i: number, n: number) => W / 2 + (i - (n - 1) / 2) * GAP;

function drawMind() {
  const answer = solve(model, task, [digits])[0]!, truth = task.answer(digits);
  const looks = attentionFor(model, task, digits, answer)[layer]!;
  const tokens = INPUT + 1, x = (i: number) => column(i, tokens), out = (o: number) => column(o, task.outputs);
  mind.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const lines: SVGElement[] = [], tiles: SVGElement[] = [];
  looks.forEach((rows, h) => rows.forEach((row, o) => row.forEach((share, s) => {
    if (share < 0.03) return;
    const shift = (h - 0.5) * 13, x1 = out(o) + shift;
    // Lines to the question go up. Lines to digits it already wrote loop underneath.
    const d = s < tokens
      ? `M${x(s) + shift} ${TOP + 30}C${x(s) + shift} ${TOP + 70} ${x1} ${LOW - 70} ${x1} ${LOW - 30}`
      : `M${out(s - tokens) + shift} ${LOW + 30}C${out(s - tokens) + shift} ${LOW + 62 + 6 * (o - s + tokens)} ${x1} ${LOW + 62 + 6 * (o - s + tokens)} ${x1} ${LOW + 30}`;
    lines.push(el("path", { d, class: `h${h}${o === picked ? " on" : ""}`, "stroke-width": (share * 11).toFixed(1), style: `opacity:${(0.12 + 0.75 * share).toFixed(2)}` }) as SVGElement);
  })));
  const tile = (cx: number, cy: number, text: string, mark = "") => {
    const g = el("g", {});
    g.append(el("rect", { class: `tile ${mark}`, x: cx - 27, y: cy - 27, width: 54, height: 54, rx: 11 }), el("text", { x: cx, y: cy + 9 }, text));
    tiles.push(g as SVGElement);
    return g as SVGElement;
  };
  [...digits.map(String), "="].forEach((t, i) => tile(x(i), TOP, t));
  // Sums are worked out ones first, the way people do on paper.
  answer.forEach((a, o) => {
    const g = tile(out(o), LOW, String(a), a === truth[o] ? "right" : "wrong");
    g.addEventListener("pointerenter", () => { picked = o; drawMind(); });
  });
  mind.classList.toggle("pick", picked >= 0);
  mind.replaceChildren(...lines, ...tiles);
  if (task.name === "add") {
    mind.append(el("text", { x: (x(2) + x(3)) / 2, y: TOP + 8, class: "small" }, "+"));
    ["ones", "tens", "hundreds", "thousands"].forEach((t, o) => mind.append(el("text", { x: out(o), y: H - 6, class: "small" }, t)));
  }
  const show = (d: number[]) => (task.name === "add" ? String(Number([...d].reverse().join(""))) : d.join(" "));
  const right = answer.join() === truth.join();
  const said = `It says ${show(answer)}. `;
  $("verdict").textContent = said + (right ? "That's right." : `The answer is ${show(truth)}.`);
  mind.setAttribute("aria-label", `${digits.join(" ")} in, ${answer.join(" ")} out, ${right ? "right" : "wrong"}`);
}
mind.addEventListener("pointerleave", () => { if (picked >= 0) { picked = -1; drawMind(); } });

function drawProgress() {
  const svg = $<SVGSVGElement>("progress"), wide = Math.max(300, svg.clientWidth);
  const L = 48, R = wide - 10, T = 12, B = 122, total = STEPS[task.name]!;
  const x = (s: number) => L + (R - L) * s / total, y = (v: number) => B - (B - T) * v;
  const now = moments[shown]!;
  svg.setAttribute("viewBox", `0 0 ${wide} 150`);
  svg.replaceChildren(
    ...[0, 0.5, 1].flatMap((v) => [el("line", { class: "grid", x1: L, x2: R, y1: y(v), y2: y(v) }), el("text", { x: L - 8, y: y(v) + 4, "text-anchor": "end" }, `${v * 100}%`)]),
    el("text", { x: L, y: 144 }, "Unseen questions answered fully right"),
    el("text", { x: R, y: 144, "text-anchor": "end" }, `${total * 32 / 1000}k examples`),
    el("path", { class: "score", d: "M" + moments.map((m) => `${x(m.step).toFixed(1)} ${y(m.score).toFixed(1)}`).join("L") }),
    el("line", { class: "now", x1: x(now.step), x2: x(now.step), y1: T, y2: B }),
    el("circle", { class: "dot", cx: x(now.step), cy: y(now.score), r: 5 }));
  svg.setAttribute("aria-label", `Score ${Math.round(now.score * 100)} percent after ${now.step * 32} examples`);
  $("moment").textContent = `${(now.step * 32).toLocaleString("en")} examples seen, ${Math.round(now.score * 100)}% of unseen questions right`;
}

let queued = false;
function show(index: number) {
  shown = index;
  slider.value = String(index);
  slider.setAttribute("aria-valuetext", `${moments[index]!.step * 32} examples`);
  if (queued) return;
  queued = true;
  requestAnimationFrame(() => {
    queued = false;
    model.load(moments[shown]!.weights);
    drawMind(); drawProgress();
  });
}

function setState(next: typeof state) {
  state = next;
  go.textContent = { new: "Start learning", running: "Pause", paused: "Keep going", done: "Start over" }[next];
}

function choose(next: Task) {
  worker?.terminate();
  worker = null;
  task = next;
  model = newModel(task, seed);
  layer = model.shape.layers - 1;
  moments = [{ step: 0, score: 0, weights: model.save() }];
  slider.max = "0"; slider.disabled = true;
  setState("new");
  const buttons = (host: Element, names: string[], on: number, click: (i: number) => void) =>
    host.replaceChildren(...names.map((n, i) => {
      const b = document.createElement("button");
      b.textContent = n; b.setAttribute("aria-pressed", String(i === on)); b.onclick = () => click(i);
      return b;
    }));
  const all = Object.values(TASKS);
  buttons($("tasks"), all.map((t) => t.label), all.indexOf(task), (i) => { seed = 1; choose(all[i]!); });
  const pickLayer = (i: number) => {
    layer = i;
    buttons($("layers"), model.shape.layers > 1 ? ["Layer 1", "Layer 2"] : [], i, (k) => { pickLayer(k); drawMind(); });
  };
  pickLayer(layer);
  show(0);
}

go.onclick = () => {
  if (state === "done") { seed++; choose(task); }
  if (!worker) {
    worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
    worker.onerror = () => { $("verdict").textContent = "The lesson stopped unexpectedly. Reload the page to try again."; setState("paused"); };
    worker.onmessage = ({ data }: MessageEvent<Moment>) => {
      const follow = shown === moments.length - 1; // stay put if the reader is looking at the past
      moments.push(data);
      slider.max = String(moments.length - 1);
      slider.disabled = false;
      if (data.step === STEPS[task.name]) setState("done");
      if (follow) show(moments.length - 1); else drawProgress();
    };
    worker.postMessage({ start: task.name, seed });
  }
  const run = state !== "running";
  worker.postMessage({ run });
  setState(run ? "running" : "paused");
};
addEventListener("resize", drawProgress);
slider.oninput = () => show(+slider.value);
$<HTMLInputElement>("digits").oninput = (e) => {
  const box = e.target as HTMLInputElement;
  box.value = box.value.replace(/\D/g, "");
  if (box.value.length === INPUT) { digits = [...box.value].map(Number); drawMind(); }
};

choose(TASKS.reverse!);
