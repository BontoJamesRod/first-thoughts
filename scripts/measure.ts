// Trains one model per seed and prints how well it does on questions it never saw.
// npm run measure -- <task> <seeds>
import { Trainer, score } from "../src/train";

const [task = "reverse", seeds = "3"] = process.argv.slice(2);
for (let seed = 1; seed <= +seeds; seed++) {
  const t = new Trainer(task, seed), start = performance.now(), log: string[] = [];
  while (t.step < t.total) {
    t.next();
    if (t.step % Math.floor(t.total / 6) === 0) log.push((100 * score(t.model, t.task, 200)).toFixed(0));
  }
  const final = (100 * score(t.model, t.task, 2000, 7)).toFixed(2);
  console.log(`${task} seed ${seed}: ${final}% of 2000 unseen, ${t.model.size} weights, ` +
    `${((performance.now() - start) / 1000).toFixed(0)} s, on the way ${log.join(" ")}`);
}
