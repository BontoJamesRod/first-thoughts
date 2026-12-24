import { afterEach, describe, expect, it } from "vitest";
import { Transformer, random } from "../src/model";
import { EQUALS, INPUT, TASKS, VOCAB, heldOut, sample } from "../src/tasks";
import { Tape, setPrecision } from "../src/tensor";
import { Trainer, attentionFor, score, solve } from "../src/train";

afterEach(() => setPrecision(32));

describe("gradients", () => {
  it("match nudging each weight by hand, for every part of the model", () => {
    setPrecision(64);
    const model = new Transformer({ vocab: 7, len: 5, dim: 8, heads: 2, layers: 2 }, 3);
    const rnd = random(5), tokens = Array.from({ length: 15 }, () => Math.floor(rnd() * 7));
    const targets = tokens.map((_, i) => (i % 5 < 2 ? -1 : Math.floor(rnd() * 7)));
    const loss = (tape = new Tape(false)) => tape.crossEntropy(model.forward(tape, tokens, 5).logits, targets);
    const tape = new Tape();
    loss(tape);
    tape.backward();
    for (const [name, t] of Object.entries(model.params)) {
      for (let k = 0; k < 6; k++) {
        const i = Math.floor(rnd() * t.data.length), keep = t.data[i]!, h = 1e-5;
        t.data[i] = keep + h; const up = loss();
        t.data[i] = keep - h; const down = loss();
        t.data[i] = keep;
        expect(Math.abs((up - down) / (2 * h) - t.grad[i]!), `${name}[${i}]`).toBeLessThan(1e-7);
      }
    }
  });
});

describe("tasks", () => {
  it("have the right answers", () => {
    expect(TASKS.reverse!.answer([1, 2, 3, 4, 5, 6])).toEqual([6, 5, 4, 3, 2, 1]);
    expect(TASKS.sort!.answer([5, 0, 9, 9, 1, 2])).toEqual([0, 1, 2, 5, 9, 9]);
    expect(TASKS.add!.answer([9, 9, 9, 0, 0, 1])).toEqual([0, 0, 0, 1]);
    expect(TASKS.add!.answer([0, 1, 2, 0, 3, 4])).toEqual([6, 4, 0, 0]);
  });
  it("keep test questions out of training", () => {
    const rnd = random(1);
    for (let i = 0; i < 2000; i++) {
      expect(heldOut(sample(rnd, true))).toBe(true);
      expect(heldOut(sample(rnd, false))).toBe(false);
    }
  });
  it("hold back about one question in ten", () => {
    const rnd = random(2), n = 20000;
    let held = 0;
    for (let i = 0; i < n; i++) if (heldOut(Array.from({ length: INPUT }, () => Math.floor(rnd() * 10)))) held++;
    expect(held / n).toBeGreaterThan(0.09);
    expect(held / n).toBeLessThan(0.11);
  });
});

describe("model", () => {
  const model = new Transformer({ vocab: VOCAB, len: 12, dim: 32, heads: 2, layers: 2 }, 1);
  it("cannot see later tokens", () => {
    const a = [1, 2, 3, 4, 5, 6, EQUALS], b = [...a.slice(0, 5), 9, 0];
    const run = (t: number[]) => Array.from(model.forward(new Tape(false), t, 7).logits.data.slice(0, 5 * VOCAB));
    expect(run(a)).toEqual(run(b));
  });
  it("splits its attention into shares that add up to 1", () => {
    const layers = attentionFor(model, TASKS.sort!, [3, 1, 4, 1, 5, 9], [1, 1, 3, 4, 5, 9]);
    for (const heads of layers) for (const rows of heads) for (const row of rows)
      expect(row.reduce((s, x) => s + x, 0)).toBeCloseTo(1, 5);
  });
  it("comes back exactly after saving", () => {
    const other = new Transformer(model.shape, 2);
    other.load(model.save());
    const q = [[1, 2, 3, 4, 5, 6]];
    expect(solve(other, TASKS.sort!, q)).toEqual(solve(model, TASKS.sort!, q));
    expect(other.save()).toEqual(model.save());
  });
});

it("scores the same whether answers are checked in one pass or written out digit by digit", () => {
  const t = new Trainer("sort", 1);
  while (t.step < 120) t.next();
  const rnd = random(999), questions = Array.from({ length: 300 }, () => sample(rnd, true));
  const right = solve(t.model, t.task, questions).filter((a, i) => a.join() === t.task.answer(questions[i]!).join()).length;
  expect(right).toBeGreaterThan(10);
  expect(right).toBeLessThan(299);
  expect(score(t.model, t.task, 300)).toBeCloseTo(right / 300, 10);
}, 120_000);

it("learns to reverse numbers it has never seen", () => {
  const t = new Trainer("reverse", 1);
  expect(score(t.model, t.task, 300)).toBeLessThan(0.01);
  while (t.step < t.total) t.next();
  expect(score(t.model, t.task, 300)).toBeGreaterThan(0.99);
}, 120_000);
