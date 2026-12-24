import { Tape, Tensor } from "./tensor";

export interface Shape { vocab: number; len: number; dim: number; heads: number; layers: number }

/** Small repeatable random number generator (mulberry32). */
export function random(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** A transformer that reads tokens left to right and guesses the next one. */
export class Transformer {
  readonly params: Record<string, Tensor> = {};

  constructor(readonly shape: Shape, seed = 1) {
    const rnd = random(seed), { vocab, len, dim, layers } = shape;
    const normal = () => Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd());
    const make = (name: string, rows: number, cols: number, spread: number, fill = 0) => {
      const t = this.params[name] = new Tensor(rows, cols);
      for (let i = 0; i < t.data.length; i++) t.data[i] = fill + (spread ? spread * normal() : 0);
    };
    const inner = 0.5 / Math.sqrt(dim) * 2;
    make("token", vocab, dim, 0.1);
    make("place", len, dim, 0.1);
    for (let l = 0; l < layers; l++) {
      for (const n of ["norm1", "norm2"]) { make(`${l}.${n}.scale`, 1, dim, 0, 1); make(`${l}.${n}.shift`, 1, dim, 0); }
      for (const n of ["q", "k", "v"]) make(`${l}.${n}`, dim, dim, inner);
      make(`${l}.mix`, dim, dim, inner / Math.sqrt(2 * layers));
      make(`${l}.up`, dim, 4 * dim, inner);
      make(`${l}.upBias`, 1, 4 * dim, 0);
      make(`${l}.down`, 4 * dim, dim, inner / 2 / Math.sqrt(2 * layers));
      make(`${l}.downBias`, 1, dim, 0);
    }
    make("norm.scale", 1, dim, 0, 1);
    make("norm.shift", 1, dim, 0);
    make("head", dim, vocab, 0.02);
  }

  get size() { return Object.values(this.params).reduce((n, t) => n + t.data.length, 0); }

  /** `tokens` holds whole sequences of `len` tokens, one after another. */
  forward(tape: Tape, tokens: ArrayLike<number>, len: number) {
    const p = (n: string) => this.params[n]!;
    const places = Array.from(tokens, (_, i) => i % len);
    const attention: ArrayLike<number>[] = [];
    let x = tape.add(tape.lookup(p("token"), tokens), tape.lookup(p("place"), places));
    for (let l = 0; l < this.shape.layers; l++) {
      const a = tape.layerNorm(x, p(`${l}.norm1.scale`), p(`${l}.norm1.shift`));
      const { out, weights } = tape.attend(tape.linear(a, p(`${l}.q`)), tape.linear(a, p(`${l}.k`)),
        tape.linear(a, p(`${l}.v`)), len, this.shape.heads);
      attention.push(weights);
      x = tape.add(x, tape.linear(out, p(`${l}.mix`)));
      const m = tape.layerNorm(x, p(`${l}.norm2.scale`), p(`${l}.norm2.shift`));
      const up = tape.relu(tape.linear(m, p(`${l}.up`), p(`${l}.upBias`)));
      x = tape.add(x, tape.linear(up, p(`${l}.down`), p(`${l}.downBias`)));
    }
    const logits = tape.linear(tape.layerNorm(x, p("norm.scale"), p("norm.shift")), p("head"));
    return { logits, attention };
  }

  /** All the weights in one array, so a moment of training can be kept and brought back. */
  save(): Float32Array {
    const out = new Float32Array(this.size);
    let at = 0;
    for (const t of Object.values(this.params)) { out.set(t.data, at); at += t.data.length; }
    return out;
  }

  load(saved: Float32Array) {
    let at = 0;
    for (const t of Object.values(this.params)) { t.data.set(saved.subarray(at, at + t.data.length)); at += t.data.length; }
  }
}

/** The Adam optimiser: each weight gets a step size that suits its own gradients. */
export class Adam {
  private t = 0;
  private m: Float32Array[]; private v: Float32Array[]; private list: Tensor[];
  constructor(model: Transformer) {
    this.list = Object.values(model.params);
    this.m = this.list.map((p) => new Float32Array(p.data.length));
    this.v = this.list.map((p) => new Float32Array(p.data.length));
  }
  step(rate: number) {
    this.t++;
    let norm = 0;
    for (const p of this.list) for (const g of p.grad) norm += g * g;
    const clip = Math.min(1, 1 / (Math.sqrt(norm) + 1e-6));
    const fixM = 1 - 0.9 ** this.t, fixV = 1 - 0.99 ** this.t;
    this.list.forEach((p, k) => {
      const m = this.m[k]!, v = this.v[k]!;
      for (let i = 0; i < m.length; i++) {
        const g = p.grad[i]! * clip;
        m[i] = 0.9 * m[i]! + 0.1 * g;
        v[i] = 0.99 * v[i]! + 0.01 * g * g;
        p.data[i]! -= rate * (m[i]! / fixM) / (Math.sqrt(v[i]! / fixV) + 1e-8);
        p.grad[i] = 0;
      }
    });
  }
}
