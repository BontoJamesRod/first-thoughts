export const EQUALS = 10;
export const VOCAB = 11;
export const INPUT = 6;

export interface Task { name: string; label: string; outputs: number; answer(digits: number[]): number[] }

const number = (d: number[]) => d.reduce((n, x) => n * 10 + x, 0);

export const TASKS: Record<string, Task> = {
  reverse: { name: "reverse", label: "Write it backwards", outputs: 6, answer: (d) => [...d].reverse() },
  sort: { name: "sort", label: "Sort the digits", outputs: 6, answer: (d) => [...d].sort((a, b) => a - b) },
  add: {
    name: "add", label: "Add two numbers", outputs: 4,
    // Ones first, the way people add on paper: each digit then depends only on what came before.
    answer: (d) => [...String(number(d.slice(0, 3)) + number(d.slice(3))).padStart(4, "0")].reverse().map(Number),
  },
};

/** One input in ten is never trained on, so the score can't come from memory. */
export function heldOut(digits: number[]): boolean {
  let h = number(digits) + 1;
  h = Math.imul(h ^ (h >>> 15), 0x2c1b3c6d);
  h = Math.imul(h ^ (h >>> 12), 0x297a2d39);
  return ((h ^ (h >>> 15)) >>> 0) % 10 === 0;
}

export function sample(rnd: () => number, forTest: boolean): number[] {
  for (;;) {
    const d = Array.from({ length: INPUT }, () => Math.floor(rnd() * 10));
    if (heldOut(d) === forTest) return d;
  }
}
