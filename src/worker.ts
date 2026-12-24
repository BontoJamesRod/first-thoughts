// Training runs here, away from the page, so the page stays smooth.
import { Trainer, score } from "./train";

export interface Moment { step: number; score: number; weights: Float32Array }

let trainer: Trainer | null = null, running = false;

function report() {
  const t = trainer!, weights = t.model.save();
  postMessage({ step: t.step, score: score(t.model, t.task, 100), weights } satisfies Moment, { transfer: [weights.buffer] });
}

function work() {
  const t = trainer;
  if (!running || !t) return;
  // Report often at first, when things change quickly.
  const gap = t.step < 60 ? 5 : t.step < 300 ? 10 : 25;
  const until = Date.now() + 100;
  do {
    t.next();
    if (t.step % gap === 0 || t.step === t.total) report();
    if (t.step === t.total) { running = false; return; }
  } while (Date.now() < until);
  setTimeout(work); // let messages such as "pause" in
}

onmessage = ({ data }: MessageEvent<{ start?: string; seed?: number; run?: boolean }>) => {
  if (data.start) trainer = new Trainer(data.start, data.seed ?? 1);
  if (data.run !== undefined && data.run !== running) { running = data.run; work(); }
};
