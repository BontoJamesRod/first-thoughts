import { Adam, Transformer, random } from "./model";
import { EQUALS, INPUT, TASKS, VOCAB, sample, type Task } from "./tasks";
import { Tape } from "./tensor";

export const BATCH = 32;
export const STEPS: Record<string, number> = { reverse: 200, sort: 500, add: 1500 };

export function newModel(task: Task, seed: number) {
  const layers = task.name === "reverse" ? 1 : 2;
  return new Transformer({ vocab: VOCAB, len: INPUT + task.outputs, dim: 32, heads: 2, layers }, seed);
}

/** The likeliest digit in the row starting at `at`. "=" is never an answer. */
function best(scores: ArrayLike<number>, at: number) {
  let top = 0;
  for (let j = 1; j < 10; j++) if (scores[at + j]! > scores[at + top]!) top = j;
  return top;
}

/** Answer several questions at once, one digit at a time, always taking the likeliest. */
export function solve(model: Transformer, task: Task, questions: number[][]): number[][] {
  const seqs = questions.map((q) => [...q, EQUALS]);
  for (let o = 0; o < task.outputs; o++) {
    const len = INPUT + 1 + o;
    const { logits } = model.forward(new Tape(false), seqs.flat(), len);
    seqs.forEach((s, b) => {
      s.push(best(logits.data, ((b + 1) * len - 1) * VOCAB));
    });
  }
  return seqs.map((s) => s.slice(INPUT + 1));
}

/** Where each answer digit looked while it was being chosen: [layer][head][output][input token]. */
export function attentionFor(model: Transformer, task: Task, question: number[], answer: number[]): number[][][][] {
  const tokens = [...question, EQUALS, ...answer.slice(0, -1)], len = tokens.length;
  return model.forward(new Tape(false), tokens, len).attention.map((w) =>
    Array.from({ length: model.shape.heads }, (_, h) =>
      Array.from({ length: task.outputs }, (_, o) => {
        const row = (h * len + INPUT + o) * len;
        return Array.from({ length: len }, (_, s) => w[row + s]!);
      })));
}

/**
 * Share of unseen questions with every digit right. The model is shown the right answer so far at
 * each position, which needs one pass instead of one per digit. If every guess is right this way,
 * writing the answer out alone gives exactly the same digits, so the score is the same.
 */
export function score(model: Transformer, task: Task, count: number, seed = 999): number {
  const rnd = random(seed), len = INPUT + task.outputs;
  let right = 0;
  for (let done = 0; done < count; done += 100) {
    const questions = Array.from({ length: Math.min(100, count - done) }, () => sample(rnd, true));
    const answers = questions.map((q) => task.answer(q));
    const { logits } = model.forward(new Tape(false), questions.flatMap((q, i) => [...q, EQUALS, ...answers[i]!.slice(0, -1)]), len);
    answers.forEach((a, b) => {
      if (a.every((digit, o) => best(logits.data, (b * len + INPUT + o) * VOCAB) === digit)) right++;
    });
  }
  return right / count;
}

export class Trainer {
  readonly task: Task;
  readonly model: Transformer;
  readonly total: number;
  step = 0;
  private adam: Adam;
  private rnd: () => number;

  constructor(name: string, seed: number) {
    this.task = TASKS[name]!;
    this.model = newModel(this.task, seed);
    this.total = STEPS[name]!;
    this.adam = new Adam(this.model);
    this.rnd = random(seed + 1000);
  }

  /** Study one batch of examples. Returns the loss before the weights moved. */
  next(): number {
    const tokens: number[] = [], targets: number[] = [];
    for (let b = 0; b < BATCH; b++) {
      const q = sample(this.rnd, false), a = this.task.answer(q);
      tokens.push(...q, EQUALS, ...a.slice(0, -1));
      targets.push(...q.map(() => -1), ...a);
    }
    const tape = new Tape();
    const loss = tape.crossEntropy(this.model.forward(tape, tokens, INPUT + this.task.outputs).logits, targets);
    tape.backward();
    this.step++;
    const warm = Math.min(1, this.step / 50), cool = 0.5 + 0.5 * Math.cos(Math.PI * this.step / this.total);
    this.adam.step(4e-3 * warm * Math.max(0.05, cool));
    return loss;
  }
}
