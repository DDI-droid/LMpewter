# LMpewter

**Can a small transformer learn a *program* instead of memorizing answers?**

![status: experimental](https://img.shields.io/badge/status-experimental-orange)
![python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue?logo=python&logoColor=white)
![PyTorch 2.9](https://img.shields.io/badge/PyTorch-2.9-ee4c2c?logo=pytorch&logoColor=white)
![license: MIT](https://img.shields.io/badge/license-MIT-green)

## Why

Language models are bad at symbolic computation. Bigger models get better at it, but they spend many parameters doing so, and much of what they do is memorized patterns, not an algorithm. Probing studies find "a bag of heuristics" and Fourier-style number features inside LLMs, not a carry procedure.

An algorithm works on inputs of any size. A lookup table only works on what it has seen.

## The question

Is there a training recipe that makes a **decoder-only transformer** learn a **program that generalizes**?

We start with **addition**:

1. Train on numbers up to *N* digits.
2. Test on numbers much longer than *N*.
3. If the model learned the algorithm, accuracy stays at 100%. If it memorized, accuracy collapses past *N*.

## Where the field stands (late 2026)

- ✅ **Solved, with help.** Two-number addition already generalizes from 20–40 training digits to 100–200 test digits (2.5–6.7×), at 95–99% exact match. It only works with hand-designed position schemes (index hints, Abacus embeddings, position coupling), digits written in reverse, and one token per digit.
- 🟡 **Partly solved.** Results swing a lot between random seeds, and long carry chains still break models. Adding many numbers and multiplying get only about 2–3× past training. Looped models help but are unreliable.
- ❌ **Open.**
  - Generalizing far (more than 10×) with a standard decoder and no hand-made position IDs.
  - Generalizing on n×n multiplication.
  - Showing that a trained model actually runs a carry algorithm.
- ♾️ **"Unbounded" needs care.** A fixed model with finite precision and fixed depth always has a horizon. Going past it needs computation that grows with the input, such as looping or chain of thought. So we will report "exact on adversarial carry chains up to length *L*, across seeds", with *L* stated.

Papers, numbers and caveats: [docs/literature.md](docs/literature.md).

## How this differs from nanochat

The code starts as a copy of [nanochat](https://github.com/karpathy/nanochat). We keep its model, optimizer and training loop, and change the rest:

- **No dataset.** Problems are generated on the fly.
- **No pretraining.** There is one training stage.
- **Small models, many settings.** We'll vary position encoding, digit order and format, depth and looping, and curriculum.

## Status

Day 0. The code is still nanochat with the chat stages removed.

- [x] Copy nanochat in as `src/`, keep the base training and eval scripts
- [ ] Synthetic addition generator (replaces `dataset.py` and `dataloader.py`)
- [ ] Tokenizer for digit tasks
- [ ] One training script, built from `scripts/base_train.py`
- [ ] Length-generalization eval: exact match by digit count, across seeds

## Layout

```
src/       model, optimizer, inference engine, checkpoints (from nanochat)
scripts/   base_train, base_eval, tok_train, tok_eval, infer_bench
tests/     unit tests
runs/      speedrun.sh, to be rewritten for our single training run
docs/      literature survey
```

## Credits

Built on [nanochat](https://github.com/karpathy/nanochat) by Andrej Karpathy (MIT), copied at commit `92d63d4`. See [LICENSE](LICENSE).
