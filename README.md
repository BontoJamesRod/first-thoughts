# First thoughts

**Watch a tiny transformer learn, from nothing, in your browser.**

### [Try it in your browser](https://bontojamesrod.github.io/first-thoughts/)

![Attention lines start out tangled, then cross into a clean X as the network learns to write six digits backwards](docs/learning.gif)

A transformer is the kind of network behind chatbots. This one starts with random weights and learns to write
digits backwards, sort them, or add two numbers. The lines show which digits it reads as it writes each answer.

Nobody tells it that writing backwards means starting from the last digit. It works that out from examples, and
you can see the moment it happens. Then drag the slider to go back to any point in the lesson and test the network
as it was, on your own digits.

## Results

One question in ten is held back from training, and these scores use only those. An answer counts only if every
digit is right. Each score is on 2,000 unseen questions.

| Task | Weights | Examples seen | Networks trained | Lowest score | Highest score |
|---|---|---|---|---|---|
| Write backwards | 13,728 | 6,400 | 5 | 100.00% | 100.00% |
| Sort | 26,304 | 16,000 | 5 | 99.70% | 99.95% |
| Add two 3-digit numbers | 26,240 | 48,000 | 3 | 99.85% | 100.00% |

The number of training steps was chosen while watching runs with the first seed, so the other seeds are the
fairer test. The examples are easy to make in any quantity, which is why a network this small can do so well.

## How it works

Everything is written from scratch in TypeScript, with no machine learning library:

- [src/tensor.ts](src/tensor.ts) does the matrix maths and works out gradients. Each operation records how to pass
  its error backwards, and training replays those records in reverse.
- [src/model.ts](src/model.ts) is the transformer (attention with two heads, layer normalisation and a feed-forward
  layer) and the Adam optimiser.
- [src/tasks.ts](src/tasks.ts) makes the questions and decides which are held back.
- [src/train.ts](src/train.ts) is the lesson and the scoring.

Training runs in a background worker. It sends back a full copy of the weights every few steps, which is what makes
the slider possible.

Sums are written ones first, the way you add on paper. Each digit then depends only on digits already worked out.

## How I know it's right

`npm test` checks every kind of gradient against nudging the weights by hand and measuring the change. It also
checks that the network can't see later digits, that held-back questions never reach training, and that a new
network goes from under 1% to over 99% on reversing.

## What it doesn't show

These are puzzles with one right answer and six digits. A network this size can't chat, and it won't handle longer
numbers than it was trained on. Thick lines show where attention looks, which is only part of how a network
reaches its answer.

## Run it

Needs Node 22 or newer.

```
npm install
npm run dev
npm run measure -- sort 3    # train three sorting networks and print their scores
```
