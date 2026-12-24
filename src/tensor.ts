// Tensors with automatic gradients. Every operation computes its result and records how to
// pass gradients back. `backward` replays those records in reverse.

type Floats = Float32Array | Float64Array;
let Store: Float32ArrayConstructor | Float64ArrayConstructor = Float32Array;
/** Training uses 32-bit numbers. The gradient tests need 64-bit ones. */
export const setPrecision = (bits: 32 | 64) => { Store = bits === 64 ? Float64Array : Float32Array; };

export class Tensor {
  data: Floats;
  grad: Floats;
  constructor(readonly rows: number, readonly cols: number, data?: Floats) {
    this.data = data ?? new Store(rows * cols);
    this.grad = new Store(rows * cols);
  }
}

export class Tape {
  private steps: (() => void)[] = [];
  /** With `recording` off, nothing is kept for the backward pass. */
  constructor(private recording = true) {}
  private record(step: () => void) { if (this.recording) this.steps.push(step); }

  backward() {
    for (let i = this.steps.length - 1; i >= 0; i--) this.steps[i]!();
    this.steps = [];
  }

  /** Pick one row of `table` for each id. */
  lookup(table: Tensor, ids: ArrayLike<number>): Tensor {
    const d = table.cols, out = new Tensor(ids.length, d);
    for (let i = 0; i < ids.length; i++)
      for (let j = 0; j < d; j++) out.data[i * d + j] = table.data[ids[i]! * d + j]!;
    this.record(() => {
      for (let i = 0; i < ids.length; i++)
        for (let j = 0; j < d; j++) table.grad[ids[i]! * d + j]! += out.grad[i * d + j]!;
    });
    return out;
  }

  add(a: Tensor, b: Tensor): Tensor {
    const out = new Tensor(a.rows, a.cols);
    for (let i = 0; i < out.data.length; i++) out.data[i] = a.data[i]! + b.data[i]!;
    this.record(() => {
      for (let i = 0; i < out.grad.length; i++) { a.grad[i]! += out.grad[i]!; b.grad[i]! += out.grad[i]!; }
    });
    return out;
  }

  /** x · w + bias */
  linear(x: Tensor, w: Tensor, bias?: Tensor): Tensor {
    const n = x.rows, k = x.cols, m = w.cols, out = new Tensor(n, m);
    for (let i = 0; i < n; i++) {
      const o = i * m;
      if (bias) for (let j = 0; j < m; j++) out.data[o + j] = bias.data[j]!;
      for (let p = 0; p < k; p++) {
        const v = x.data[i * k + p]!, r = p * m;
        if (v !== 0) for (let j = 0; j < m; j++) out.data[o + j]! += v * w.data[r + j]!;
      }
    }
    this.record(() => {
      for (let i = 0; i < n; i++) {
        const o = i * m;
        if (bias) for (let j = 0; j < m; j++) bias.grad[j]! += out.grad[o + j]!;
        for (let p = 0; p < k; p++) {
          const v = x.data[i * k + p]!, r = p * m;
          let s = 0;
          for (let j = 0; j < m; j++) {
            const g = out.grad[o + j]!;
            s += g * w.data[r + j]!;
            w.grad[r + j]! += v * g;
          }
          x.grad[i * k + p]! += s;
        }
      }
    });
    return out;
  }

  relu(x: Tensor): Tensor {
    const out = new Tensor(x.rows, x.cols);
    for (let i = 0; i < x.data.length; i++) out.data[i] = Math.max(0, x.data[i]!);
    this.record(() => { for (let i = 0; i < x.data.length; i++) if (x.data[i]! > 0) x.grad[i]! += out.grad[i]!; });
    return out;
  }

  /** Give each row mean 0 and spread 1, then apply a learned scale and shift. */
  layerNorm(x: Tensor, scale: Tensor, shift: Tensor): Tensor {
    const d = x.cols, out = new Tensor(x.rows, d), unit = new Store(x.data.length), inv = new Store(x.rows);
    for (let i = 0; i < x.rows; i++) {
      let mean = 0, varSum = 0;
      for (let j = 0; j < d; j++) mean += x.data[i * d + j]! / d;
      for (let j = 0; j < d; j++) varSum += (x.data[i * d + j]! - mean) ** 2 / d;
      inv[i] = 1 / Math.sqrt(varSum + 1e-5);
      for (let j = 0; j < d; j++) {
        unit[i * d + j] = (x.data[i * d + j]! - mean) * inv[i]!;
        out.data[i * d + j] = unit[i * d + j]! * scale.data[j]! + shift.data[j]!;
      }
    }
    this.record(() => {
      for (let i = 0; i < x.rows; i++) {
        let mean = 0, along = 0;
        for (let j = 0; j < d; j++) {
          const g = out.grad[i * d + j]!, u = unit[i * d + j]!;
          scale.grad[j]! += g * u;
          shift.grad[j]! += g;
          mean += g * scale.data[j]! / d;
          along += g * scale.data[j]! * u / d;
        }
        for (let j = 0; j < d; j++)
          x.grad[i * d + j]! += inv[i]! * (out.grad[i * d + j]! * scale.data[j]! - mean - along * unit[i * d + j]!);
      }
    });
    return out;
  }

  /**
   * Causal multi-head attention. Rows are `batch` sequences of `len` tokens, one after another.
   * Returns the mixed values and the weights, laid out as [batch, head, to, from].
   */
  attend(q: Tensor, k: Tensor, v: Tensor, len: number, heads: number): { out: Tensor; weights: Floats } {
    const d = q.cols, hd = d / heads, batch = q.rows / len, norm = 1 / Math.sqrt(hd);
    const out = new Tensor(q.rows, d), weights = new Store(batch * heads * len * len);
    const each = (visit: (to: number, from: number, w: number, h: number, last: number) => void) => {
      for (let b = 0; b < batch; b++) for (let h = 0; h < heads; h++) for (let t = 0; t < len; t++)
        for (let s = 0; s <= t; s++)
          visit((b * len + t) * d + h * hd, (b * len + s) * d + h * hd, ((b * heads + h) * len + t) * len + s, t, s);
    };
    for (let b = 0; b < batch; b++) for (let h = 0; h < heads; h++) for (let t = 0; t < len; t++) {
      const row = ((b * heads + h) * len + t) * len, qi = (b * len + t) * d + h * hd;
      let max = -Infinity, sum = 0;
      for (let s = 0; s <= t; s++) {
        const ki = (b * len + s) * d + h * hd;
        let dot = 0;
        for (let j = 0; j < hd; j++) dot += q.data[qi + j]! * k.data[ki + j]!;
        weights[row + s] = dot * norm;
        max = Math.max(max, dot * norm);
      }
      for (let s = 0; s <= t; s++) sum += weights[row + s] = Math.exp(weights[row + s]! - max);
      for (let s = 0; s <= t; s++) weights[row + s]! /= sum;
    }
    each((to, from, w) => { for (let j = 0; j < hd; j++) out.data[to + j]! += weights[w]! * v.data[from + j]!; });
    this.record(() => {
      const back = new Store(weights.length);
      each((to, from, w) => {
        let g = 0;
        for (let j = 0; j < hd; j++) {
          g += out.grad[to + j]! * v.data[from + j]!;
          v.grad[from + j]! += weights[w]! * out.grad[to + j]!;
        }
        back[w] = g;
      });
      const mean = new Store(batch * heads * len);
      each((_to, _from, w) => { mean[Math.floor(w / len)]! += weights[w]! * back[w]!; });
      each((to, from, w) => {
        const g = weights[w]! * (back[w]! - mean[Math.floor(w / len)]!) * norm;
        for (let j = 0; j < hd; j++) { q.grad[to + j]! += g * k.data[from + j]!; k.grad[from + j]! += g * q.data[to + j]!; }
      });
    });
    return { out, weights };
  }

  /** Average surprise at the right answers. Rows whose target is -1 are ignored. */
  crossEntropy(logits: Tensor, targets: ArrayLike<number>): number {
    const m = logits.cols, probs = new Store(logits.data.length);
    let loss = 0, count = 0;
    for (let i = 0; i < logits.rows; i++) {
      if (targets[i]! < 0) continue;
      count++;
      let max = -Infinity, sum = 0;
      for (let j = 0; j < m; j++) max = Math.max(max, logits.data[i * m + j]!);
      for (let j = 0; j < m; j++) sum += probs[i * m + j] = Math.exp(logits.data[i * m + j]! - max);
      for (let j = 0; j < m; j++) probs[i * m + j]! /= sum;
      loss -= Math.log(Math.max(probs[i * m + targets[i]!]!, 1e-30));
    }
    this.record(() => {
      for (let i = 0; i < logits.rows; i++) if (targets[i]! >= 0)
        for (let j = 0; j < m; j++) logits.grad[i * m + j]! += (probs[i * m + j]! - (j === targets[i] ? 1 : 0)) / count;
    });
    return loss / count;
  }
}
